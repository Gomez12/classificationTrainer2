"""Train a small LoRA adapter on synthetic catalogue option ranking."""

import argparse
from pathlib import Path
import random
import sys
from time import perf_counter

TASK = Path(__file__).resolve().parents[1]
ROOT = TASK.parents[1]
BUNDLE = TASK / "deliverables/agenttrained"
TRAINING = TASK / "datasets/syntheticdata/v1.jsonl"
TRAINING_MANIFEST = TRAINING.with_suffix(".manifest.json")
sys.path[:0] = [str(ROOT), str(BUNDLE)]
from framework.datasets.registry import read_jsonl, validate_split_groups
from framework.methodology.state import digest, read_json, write_json
from runtime.classifier import Classifier
from runtime.ingest import normalized
from runtime.semantic import ABSTAIN, CHOICES, messages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--adapter-path", type=Path, help="Resume from a saved adapter with a fresh optimizer")
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--seed", type=int, default=14027)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    metadata = read_json(TRAINING_MANIFEST)
    if metadata["split"] != "train" or metadata["sha256"] != digest(TRAINING):
        raise ValueError("Training data differ from the registered training split")
    rows = read_jsonl(TRAINING)
    validation = read_jsonl(TASK / "datasets/checkdata/goldensynthetic/v1.jsonl")
    protected_path = TASK / "datasets/checkdata/golden/verified.jsonl"
    protected = read_jsonl(protected_path) if protected_path.exists() else []
    validate_split_groups({"train": rows, "development": validation, "protected": protected},
                          lambda row: (row["group"], row["evidence_key"]))
    if any(row["label_status"] != "synthetic" for row in rows):
        raise ValueError("This training recipe accepts reviewed synthetic training records")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    classifier = Classifier(BUNDLE, args.model_dir, args.device, method="semantic-fuzzy", policy=args.policy)
    classifier.warm()
    model = classifier.model
    args.output.mkdir(parents=True, exist_ok=False)
    if args.adapter_path:
        base = PeftModel.from_pretrained(model.model, args.adapter_path, local_files_only=True, is_trainable=True)
    else:
        base = get_peft_model(model.model, LoraConfig(
            r=8, lora_alpha=16, target_modules=r".*layers\.22\.self_attn\.(q_proj|v_proj)",
            lora_dropout=0.0, task_type="CAUSAL_LM",
        ))
    base.train()
    trainable = [parameter for parameter in base.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=0.00035)
    history = []
    start = perf_counter()
    # Start with one variant per product, then shuffle additional formatting variants.
    unique = list({row["evidence_key"]: row for row in reversed(rows)}.values())
    rng.shuffle(unique)
    for step in range(1, args.steps + 1):
        row = unique[(step - 1) % len(unique)] if step <= len(unique) else rng.choice(rows)
        product = normalized(row["input"], "synthetic-training", row["id"])
        ranked = model_paths = [
            path for path, _ in classifier.catalog.retrieve(product.evidence, 6, True)
        ]
        expected = row["expected"]
        if expected and expected not in ranked:
            model_paths = ranked[:5] + [expected]
        if len(model_paths) < 2:
            model_paths = list(dict.fromkeys(model_paths + rng.sample(list(classifier.catalog.leaves), 4)))
        rng.shuffle(model_paths)
        options = CHOICES[:len(model_paths)] + ABSTAIN
        correct = options[model_paths.index(expected)] if expected else ABSTAIN
        encoded = model.encode(messages(classifier.instructions, product.evidence, classifier.catalog, model_paths))
        optimizer.zero_grad(set_to_none=True)
        scores = base(**encoded, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        weights = torch.stack([scores[model.tokens[letter]].max() for letter in options]).unsqueeze(0)
        target = torch.tensor([options.index(correct)], device=model.device)
        loss = torch.nn.functional.cross_entropy(weights, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        event = {"step": step, "loss": float(loss.detach()), "elapsed_seconds": perf_counter() - start}
        history.append(event)
        if step % 6 == 0 or step == args.steps:
            base.save_pretrained(args.output / f"step-{step:03}", safe_serialization=True)
        write_json(args.output / "progress.json", {
            "seed": args.seed, "device": model.device, "steps": args.steps, "history": history,
            "trainable_parameters": sum(parameter.numel() for parameter in trainable),
            "training_sha256": metadata["sha256"],
        })
        print(event, flush=True)


if __name__ == "__main__":
    main()
