"""Fit a regularized evidence-sufficiency head on GS1 semantic query vectors."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import monotonic

from semantic import ASSETS, TASK, digest, read_tsv
from semantic_retrieval import query_vectors

sys.path.insert(0, str(TASK / "deliverables/agenttrained/runtime"))
from infer import Engine, ProductText


def vectors(engine, rows):
    engine.tok.padding_side = "right"
    engine.verifier.set_adapter("query")
    with engine.torch.no_grad():
        return engine.torch.cat([
            query_vectors(engine.torch, engine.tok, engine.query, [ProductText.clean(row["evidence"])],
                          engine.center, engine.config["use_views"])
            for row in rows
        ])


def labels(features, rows):
    return features.new_tensor([int(row["sufficient"]) for row in rows])


def fit(torch, features, target, penalty):
    model = torch.nn.Linear(features.shape[1], 1, device=features.device)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    optimizer = torch.optim.LBFGS(model.parameters(), max_iter=80, line_search_fn="strong_wolfe")
    positive = target.sum()
    weights = torch.where(target > 0, len(target) / (2 * positive),
                          len(target) / (2 * (len(target) - positive)))

    def objective():
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            model(features).squeeze(1), target, weight=weights,
        ) + penalty * model.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(objective)
    return model


def summarize(rows, probabilities, cutoff):
    predictions = []
    counts = Counter(sufficient=0, insufficient=0, false_abstain=0, correctly_abstained=0)
    for row, probability in zip(rows, probabilities, strict=True):
        sufficient = row["sufficient"] == "1"
        abstained = probability < cutoff
        counts["sufficient" if sufficient else "insufficient"] += 1
        counts["false_abstain"] += sufficient and abstained
        counts["correctly_abstained"] += not sufficient and abstained
        predictions.append({"source_group": row["source_group"], "sufficient": sufficient,
                            "locale": row["locale"], "probability": probability, "abstained": abstained})
    return {"n": len(rows), **counts, "predictions": predictions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = (TASK / args.output).resolve()
    if not out.is_relative_to(ASSETS / "sessions"):
        parser.error("Choose an output directory under task sessions")
    started = monotonic()
    config = json.loads(args.config.read_text())
    evaluation_key = "confirmation" if "checkpoint" in config else "development"
    evaluation = read_tsv(config[evaluation_key])
    training = read_tsv(config["training"]) if evaluation_key == "development" else []
    groups = [row["source_group"] for row in training + evaluation]
    if len(groups) != len(set(groups)):
        raise ValueError("Training and development require independent groups")
    for rows in ([training, evaluation] if training else [evaluation]):
        if {row["sufficient"] for row in rows} != {"0", "1"}:
            raise ValueError("Both labels are required in each split")
    manifest = TASK / config["manifest"]
    settings = json.loads(manifest.read_text())
    engine = Engine(settings, with_enrichment=False, requirements_profile=None, device=config.get("device", "cuda"))
    torch = engine.torch
    if training:
        train_vectors = vectors(engine, training)
        model = fit(torch, train_vectors, labels(train_vectors, training), config["penalty"])
        weight, bias = model.weight.detach().squeeze(0), model.bias.detach()
    else:
        checkpoint = TASK / config["checkpoint"]
        if digest(checkpoint) != config["checkpoint_sha256"]:
            raise ValueError("Evidence gate checkpoint does not match the frozen fingerprint")
        model_device = engine.center.device
        data = torch.load(checkpoint, map_location=model_device, weights_only=True)
        weight, bias = data["weight"], data["bias"]
    with torch.no_grad():
        probabilities = (vectors(engine, evaluation) @ weight + bias).sigmoid().tolist()
    aggregate = summarize(evaluation, probabilities, config["cutoff"])
    out.mkdir(parents=True, exist_ok=True)
    if training:
        artifact = out / "evidence-gate.pt"
        torch.save({"weight": weight.cpu(), "bias": bias.cpu()}, artifact)
    else:
        artifact = checkpoint
    receipt = {
        **aggregate, "split": evaluation_key, "cutoff": config["cutoff"],
        evaluation_key + "_sha256": digest(TASK / config[evaluation_key]),
        "manifest_sha256": digest(manifest), "artifact_sha256": digest(artifact),
        "seconds": monotonic() - started,
    }
    if training:
        receipt.update(training_groups=len(training), training_sha256=digest(TASK / config["training"]))
    (out / "evidence-gate.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print({key: value for key, value in receipt.items() if key != "predictions"}, flush=True)


if __name__ == "__main__":
    main()
