"""Teach the pinned local model to phrase sold-item search queries."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from random import Random
from time import monotonic, perf_counter

from train import BUNDLE, TRAINING, training_inventory
from framework.methodology.state import digest, write_json
from framework.release_management.releases import verify
from query_reformulation import query_messages
from runtime.classifier import Classifier
from runtime.ingest import normalized


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--dataset", type=Path, default=TRAINING)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--learning-rate", required=True, type=float)
    parser.add_argument("--retrieval", choices=("semantic-fusion",), default="semantic-fusion")
    parser.add_argument("--natural-every", type=int, default=2)
    parser.add_argument("--authored-scope-every", type=int, default=0)
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--bundle-sha256")
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--wall-deadline", type=datetime.fromisoformat, required=True)
    args = parser.parse_args()
    if args.steps < 1 or args.learning_rate <= 0 or args.natural_every < 2:
        parser.error("Training requires positive steps and learning rate and a natural-example interval of at least two")
    if args.authored_scope_every and (args.authored_scope_every < 2 or not args.bundle_sha256):
        parser.error("Scoped query fitting requires an explicit interval and a pinned sealed catalog")
    import torch
    from peft import LoraConfig, get_peft_model

    rows, metadata = training_inventory(args.dataset)
    if args.authored_scope_every:
        bundle = verify(args.bundle)
        if (digest(args.bundle / "manifest.json") != args.bundle_sha256
                or metadata["catalog_sha256"] != bundle["catalog"]["sha256"]):
            raise ValueError("The query training set requires its original sealed catalog")
    rng = Random(args.seed)
    torch.manual_seed(args.seed)
    classifier = Classifier(args.bundle, args.model_dir, method=args.retrieval)
    classifier.warm()
    model, catalog = classifier.model, classifier.catalog
    distinct = {row["evidence_key"]: row for row in rows}
    ordinary, natural, scoped = [], [], []
    for row in distinct.values():
        path = row["expected"]
        query = (catalog.nodes[path].get("en") or "") if path else "UNKNOWN"
        explicit = row.get("source_profile") == "teacher-authored-catalog-scope"
        if args.authored_scope_every and explicit:
            query = row["query_target"]
            if (query == "UNKNOWN") != (path is None):
                raise ValueError("The authored scope target disagrees with the reviewed catalog label")
        if not query or not 1 <= len(query.split()) <= 12 or len(query) > 130:
            continue
        product = normalized(row["input"], "synthetic-query-training", row["id"])
        if product.reason:
            raise ValueError(f"An invalid training input cannot teach query formulation: {row['id']}")
        evidence = row["model_evidence"] if args.authored_scope_every else product.evidence
        if not evidence.strip():
            raise ValueError("A query-training article has no normalized model evidence")
        subset = scoped if explicit and args.authored_scope_every else (
            natural if row.get("source_profile") == "teacher-authored-natural-training" else ordinary)
        subset.append((evidence, query, row["group"]))
    rng.shuffle(ordinary)
    rng.shuffle(natural)
    rng.shuffle(scoped)
    if not natural or not ordinary:
        raise ValueError("Query adaptation requires authored and catalog-derived examples")
    if args.authored_scope_every and not scoped:
        raise ValueError("Scoped query fitting requires authored ambiguity cases")
    stop_token = model.tokenizer.eos_token_id
    if stop_token is None:
        raise ValueError("The pinned tokenizer must define the model's end token")
    args.output.mkdir(parents=True, exist_ok=False)
    base = get_peft_model(model.model, LoraConfig(
        r=8, lora_alpha=16, target_modules=r".*layers\.(6|14|22)\.self_attn\.(q_proj|v_proj)",
        lora_dropout=0.0, task_type="CAUSAL_LM",
    ))
    base.train()
    trainable = [parameter for parameter in base.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)
    history = []
    targets = Counter()
    groups = set()
    started = perf_counter()
    for step in range(1, args.steps + 1):
        if (monotonic() >= args.deadline - 16
                or datetime.now(timezone.utc) >= args.wall_deadline - timedelta(seconds=16)):
            if history and (step - 1) % 6:
                base.save_pretrained(args.output / f"step-{step - 1:03d}", safe_serialization=True)
            break
        scoped_steps = step // args.authored_scope_every if args.authored_scope_every else 0
        scoped_example = bool(args.authored_scope_every and step % args.authored_scope_every == 0)
        other_step = step - scoped_steps
        authored_steps = other_step // args.natural_every
        authored = not scoped_example and other_step % args.natural_every == 0
        if scoped_example:
            evidence, query, group = scoped[(scoped_steps - 1) % len(scoped)]
        elif authored:
            evidence, query, group = natural[(authored_steps - 1) % len(natural)]
        else:
            evidence, query, group = ordinary[(other_step - authored_steps - 1) % len(ordinary)]
        prefix = model.encode(query_messages(evidence))["input_ids"]
        answer = model.tokenizer.encode(query, add_special_tokens=False)
        target = torch.tensor([*answer, stop_token], dtype=torch.long, device=model.device)
        inputs = torch.cat((prefix, target.unsqueeze(0)), dim=1)
        mask = torch.ones_like(inputs)
        optimizer.zero_grad(set_to_none=True)
        produced = base(input_ids=inputs, attention_mask=mask, use_cache=False,
                        logits_to_keep=len(target) + 1).logits[0, :-1].float()
        if produced.size(0) != len(target):
            raise ValueError("The model did not expose the expected answer positions")
        loss = torch.nn.functional.cross_entropy(produced, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        targets["unidentified" if query == "UNKNOWN" else "catalogue_phrase"] += 1
        targets["authored"] += authored
        targets["authored_scope"] += scoped_example
        groups.add(group)
        event = {"step": step, "loss": float(loss.detach()), "elapsed_seconds": perf_counter() - started}
        history.append(event)
        if step % 6 == 0 or step == args.steps:
            base.save_pretrained(args.output / f"step-{step:03d}", safe_serialization=True)
        write_json(args.output / "progress.json", {
            "objective": "sold_item_query", "steps": args.steps, "seed": args.seed, "device": model.device,
            "history": history, "training_records": len(natural) + len(ordinary) + len(scoped),
            "training_sha256": metadata["sha256"],
            "trainable_parameters": sum(parameter.numel() for parameter in trainable),
            "targets": dict(targets), "learning_rate": args.learning_rate,
            **({"query_scope": {"groups_seen": len(groups), "scope_every": args.authored_scope_every,
                               "bundle_sha256": args.bundle_sha256}} if args.authored_scope_every else {}),
        })
        print(event, flush=True)


if __name__ == "__main__":
    main()
