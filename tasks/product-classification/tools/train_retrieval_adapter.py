"""Train pinned LFM3 article and catalog representations with hard contrast pairs."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
import random
from time import monotonic, perf_counter

from embedding_trial import catalog_text
from framework.methodology.state import digest, write_json
from framework.release_management.releases import verify
from runtime.classifier import Classifier
from train import training_inventory


def article_text(evidence):
    return f"Match the sold article to its catalog category.\n{evidence}"


def leaf_text(catalog, leaf, language):
    return "Catalog category.\n" + catalog_text(catalog, leaf, language)


def family_text(catalog, family):
    parent = family.rsplit("/", 1)[0]
    labels = (tuple(catalog.nodes[path].get(tag) for path in (parent, family))
              for tag in ("nl-NL", "en", "fr", "de"))
    descriptions = (" > ".join(label for label in path if label) for path in labels)
    return "Catalog category family.\n" + " | ".join(dict.fromkeys(descriptions))


def embeddings(model, texts, tokens, adapted=None):
    torch = model.torch
    encoder = (adapted.get_base_model() if adapted is not None else model.model).model
    inputs = model.tokenizer(texts, padding=True, truncation=True, max_length=tokens,
                             add_special_tokens=True, return_tensors="pt").to(model.device)
    hidden = encoder(**inputs, use_cache=False).last_hidden_state
    positions = inputs["attention_mask"].long().sum(1) - 1
    indices = torch.arange(len(texts), device=model.device)
    return torch.nn.functional.normalize(hidden[indices, positions].float(), dim=1)


def training_contrasts(rows):
    articles = defaultdict(dict)
    for row in rows:
        if not row["expected"]:
            continue
        supported = row["supported"]
        if type(supported) is not bool or supported != (row["expected"] == row["candidate"]):
            raise ValueError("Invalid catalog support label")
        examples = articles[row["evidence_key"]]
        if supported in examples:
            raise ValueError("An article has multiple training targets for the same contrast role")
        examples[supported] = row
    contrasts = []
    for matches in articles.values():
        if not {True, False}.issubset(matches):
            continue
        first, second = matches[True], matches[False]
        if first["expected"] != second["expected"] or first["model_evidence"] != second["model_evidence"]:
            raise ValueError("The catalog contrast does not share the same sold article")
        contrasts.append((first, second))
    return contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--bundle-sha256")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--retrieval", choices=("semantic-fusion",), required=True)
    parser.add_argument("--natural-every", type=int, default=3)
    parser.add_argument("--token-limit", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=0.12)
    parser.add_argument("--embedding-unit", choices=("leaf", "family"), default="leaf")
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--wall-deadline", type=datetime.fromisoformat, required=True)
    args = parser.parse_args()
    if (args.steps < 1 or args.natural_every < 2 or args.token_limit < 64
            or not 0 < args.temperature < 1 or args.learning_rate <= 0):
        parser.error("Training controls are out of range")
    import torch
    from peft import LoraConfig, get_peft_model

    rows, metadata = training_inventory(args.dataset)
    manifest = verify(args.bundle)
    if args.embedding_unit == "family" and (metadata.get("contrast_unit") != "family" or not args.bundle_sha256):
        raise ValueError("Family retrieval needs audited distinct family pairs and a pinned ranking bundle")
    if args.bundle_sha256 and digest(args.bundle / "manifest.json") != args.bundle_sha256:
        raise ValueError("The measured reference ranking bundle changed")
    if (metadata["catalog_version"], metadata["catalog_sha256"]) != (
            manifest["catalog"]["version"], manifest["catalog"]["sha256"]):
        raise ValueError("Training data require a different official catalog")
    contrasts = training_contrasts(rows)
    rng = random.Random(args.seed)
    rng.shuffle(contrasts)
    natural = [pair for pair in contrasts if pair[0]["source_profile"] == "teacher-authored-natural-training"]
    others = [pair for pair in contrasts if pair[0]["source_profile"] != "teacher-authored-natural-training"]
    if not natural or not others:
        raise ValueError("The training experiment requires both authored and catalog-derived cases")
    torch.manual_seed(args.seed)
    engine = Classifier(args.bundle, args.model_dir, method=args.retrieval)
    engine.warm()
    model, catalog = engine.model, engine.catalog
    training_families = []
    if args.embedding_unit == "family":
        training_families = sorted({row["candidate"].rsplit("/", 1)[0] for pair in contrasts for row in pair})
        if len(training_families) < 4:
            raise ValueError("Family contrast training requires four independently labeled families")
    model.tokenizer.padding_side = "right"
    adapter = get_peft_model(model.model, LoraConfig(
        r=8, lora_alpha=16, target_modules=r".*layers\.22\.self_attn\.(q_proj|v_proj)",
        lora_dropout=0.0, task_type="CAUSAL_LM",
    ))
    adapter.train()
    parameters = [parameter for parameter in adapter.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("No LoRA parameters were selected")
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate)
    args.output.mkdir(parents=True, exist_ok=False)
    history, targets = [], Counter()
    wall_limit = args.wall_deadline - timedelta(seconds=12)
    started = perf_counter()
    label = torch.zeros(1, dtype=torch.long, device=model.device)
    for step in range(1, args.steps + 1):
        if monotonic() >= args.deadline - 12 or datetime.now(timezone.utc) >= wall_limit:
            break
        authored = step % args.natural_every == 0
        if authored:
            exact, alternative = natural[(step // args.natural_every - 1) % len(natural)]
        else:
            exact, alternative = others[(step - step // args.natural_every - 1) % len(others)]
        group_language = exact["parsed_language"]
        if args.embedding_unit == "family":
            positive = exact["candidate"].rsplit("/", 1)[0]
            negative = alternative["candidate"].rsplit("/", 1)[0]
            if negative == positive or negative not in training_families:
                raise ValueError("Expected a distinct negative from the audited training family pool")
            extra = rng.sample([family for family in training_families if family not in {positive, negative}], 2)
            texts = (article_text(exact["model_evidence"]),
                     *(family_text(catalog, family) for family in (positive, negative, *extra)))
        else:
            texts = (article_text(exact["model_evidence"]),
                     leaf_text(catalog, exact["candidate"], group_language),
                     leaf_text(catalog, alternative["candidate"], group_language))
        optimizer.zero_grad(set_to_none=True)
        representations = embeddings(model, texts, args.token_limit, adapted=adapter)
        similarity = (representations[1:] @ representations[0]) / args.temperature
        loss = torch.nn.functional.cross_entropy(similarity.unsqueeze(0), label)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        targets[alternative["contrast"]] += 1
        targets["authored"] += authored
        event = {"step": step, "loss": float(loss.detach()), "elapsed_seconds": perf_counter() - started,
                 "exact_above_alternative": bool(similarity[0].detach() > similarity[1].detach())}
        history.append(event)
        if step % 6 == 0 or step == args.steps:
            adapter.save_pretrained(args.output / f"step-{step:03}", safe_serialization=True)
        write_json(args.output / "progress.json", {
            "steps": args.steps, "history": history, "device": model.device, "seed": args.seed,
            "trainable_parameters": sum(parameter.numel() for parameter in parameters), "objective": "catalog_embedding",
            "training_sha256": metadata["sha256"], "training_records": len(contrasts), "targets": dict(targets),
            "learning_rate": args.learning_rate, "temperature": args.temperature, "token_limit": args.token_limit,
            **({"embedding_unit": "family", "indexed_train_families": len(training_families),
               "bundle_sha256": args.bundle_sha256} if training_families else {}),
        })
        print(event, flush=True)
    if history and history[-1]["step"] % 6:
        final = args.output / f"step-{history[-1]['step']:03}"
        if not final.exists():
            adapter.save_pretrained(final, safe_serialization=True)


if __name__ == "__main__":
    main()
