"""Fine-tune LFM3 as a contrastive encoder for ETIM candidate retrieval."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn.functional import cross_entropy

from runtime.decisions import CLASS_LIMIT
from runtime.dense import DenseSearch, describe, query_text
from runtime.model import ChoiceModel, verify_model_files
from tools.compare_search import original_evidence
from tools.prepare_cases import ARTIFACTS, read_rows


def load_dense_search(config, catalogs):
    ref = config["models"][0]
    model_path = Path("../..") / ref["download_path"]
    verify_model_files(model_path, ref["files"])
    return DenseSearch(ChoiceModel(model_path, Path("../..") / config["dense_adapter"]), catalogs)


def measure(model, catalogs, panels):
    start = monotonic()
    index = DenseSearch(model, catalogs)
    out = {}
    for name, panel in panels.items():
        rankings = index([(row["version"], row["evidence"]) for row in panel])
        counts = Counter()
        for row, rank in zip(panel, rankings, strict=True):
            counts["cases"] += 1
            for limit in (1, 8, 16, 32, CLASS_LIMIT, CLASS_LIMIT * 2):
                counts[str(limit)] += row["class_id"] in rank[:limit]
        out[name] = counts
    return {"seconds": monotonic() - start, "recall_counts": out}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = json.loads(parser.parse_args().config.read_text())
    catalogs = json.loads((ARTIFACTS / "catalogs.json").read_text())
    natural = json.loads(Path(config["natural_panel"]).read_text())
    natural = [{**row, "version": "10.0"} for row in natural]
    panels = {"natural_development": natural}
    # Repeatedly rebuilding all five indexes is unnecessary for this pilot.
    validation_catalogs = {"10.0": catalogs["10.0"]}
    model_ref = config["models"][0]
    model_path = Path("../..") / model_ref["download_path"]
    verify_model_files(model_path, model_ref["files"])
    rng = Random(config["seed"])
    torch.manual_seed(config["seed"])
    model = ChoiceModel(model_path, training=True)
    output = ARTIFACTS / config["id"]
    output.mkdir(exist_ok=True)
    reports = {}
    with model.model.disable_adapter():
        reports["base"] = measure(model, validation_catalogs, panels)
    print("base", reports["base"], flush=True)
    train_file = config["train_split"] + ".jsonl"
    with (ARTIFACTS / train_file).open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != config["train_sha256"]:
            raise ValueError("Training data changed after the run was configured")
    train = [row for row in read_rows(train_file) if row["kind"] == "class"]
    train = [{**row, "evidence": original_evidence(row)} for row in train]
    optimizer = torch.optim.AdamW((p for p in model.model.parameters() if p.requires_grad),
                                  lr=config["learning_rate"], fused=True)
    cursor, losses = 0, []
    rng.shuffle(train)
    step_start = monotonic()
    model.model.train()
    batch_size = config["batch_size"]
    for step in range(1, config["steps"] + 1):
        if cursor + batch_size > len(train):
            rng.shuffle(train)
            cursor = 0
        rows = train[cursor:cursor + batch_size]
        cursor += batch_size
        descriptions = [describe(catalogs[row["version"]]["Class"][row["class_id"]], row["locale"])
                        for row in rows]
        samples = [query_text(row["evidence"]) for row in rows] + descriptions
        optimizer.zero_grad(set_to_none=True)
        vectors = model.embed(samples)
        queries, labels = vectors[:batch_size], vectors[batch_size:]
        scores = (queries @ labels.T) / .06
        duplicates = torch.tensor([[a["class_id"] == b["class_id"] for b in rows] for a in rows],
                                  device="cuda")
        diagonal = torch.eye(batch_size, dtype=torch.bool, device="cuda")
        scores = scores.masked_fill(duplicates & ~diagonal, -1e9)
        target = torch.arange(batch_size, device="cuda")
        loss = .5 * (cross_entropy(scores, target) + cross_entropy(scores.T, target))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
        if step % 25 == 0:
            print(f"step={step} loss={sum(losses[-25:])/len(losses[-25:]):.4f} "
                  f"elapsed={monotonic()-step_start:.1f}s", flush=True)
        if step in config["checkpoints"] or step == config["steps"]:
            name = f"step-{step:04d}"
            model.model.save_pretrained(output / name)
            reports[name] = measure(model, validation_catalogs, panels)
            reports[name]["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
            (output / "metrics.json").write_text(json.dumps(reports, indent=2) + "\n")
            print(name, reports[name], flush=True)
            model.model.train()


if __name__ == "__main__":
    main()
