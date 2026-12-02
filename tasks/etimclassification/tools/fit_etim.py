"""Compare base LFM3 with group-separated ETIM LoRA checkpoints."""

import argparse
from collections import Counter, defaultdict
import json
from hashlib import file_digest
from pathlib import Path
from random import Random
from time import monotonic
from contextlib import nullcontext

import torch
from torch.nn.functional import cross_entropy
from torch.utils.checkpoint import checkpoint as recompute

from runtime.decisions import CLASS_CHOICES, UNKNOWN
from runtime.model import ChoiceModel, verify_model_files
from tools.gpu_capacity import wait_for_gpu
from tools.prepare_cases import ARTIFACTS, read_rows


ALPHABET = (*CLASS_CHOICES, UNKNOWN)


def batches(rows, size, *, rng=None):
    pool = list(rows)
    if rng:
        rng.shuffle(pool)
    for start in range(0, len(pool), size * 12):
        bucket = sorted(pool[start:start + size * 12], key=lambda row: len(row["tokens"]))
        chunks = [bucket[offset:offset + size] for offset in range(0, len(bucket), size)]
        if rng:
            rng.shuffle(chunks)
        yield from chunks


def infer(model, rows, size):
    model.model.eval()
    outputs = {}
    with torch.inference_mode():
        for batch in batches(rows, size):
            logits = model.logits([row["tokens"] for row in batch], [len(row["options"]) for row in batch])
            for row, index in zip(batch, logits.argmax(-1).tolist()):
                outputs[row["ordinal"]] = ALPHABET[index]
    return outputs


def summarize(rows, predictions):
    metrics, groups = defaultdict(Counter), defaultdict(lambda: defaultdict(list))
    decisions = {}
    classes = {}
    for row in rows:
        prediction = predictions[row["ordinal"]]
        selected = None if prediction == UNKNOWN else row["options"][ALPHABET.index(prediction)]
        decisions[row["ordinal"]] = selected
        if row["kind"] == "class":
            classes[(row["id"], row["version"], row["locale"])] = selected

    def record(key, row, selected):
        target = row["target"]
        c = metrics[key]
        c["cases"] += 1
        c["correct"] += selected == target
        c["abstained"] += selected is None
        c["eligible"] += target is not None
        c["filled"] += selected is not None
        c["true_positive"] += selected is not None and selected == target
        c["offered"] += target is not None and target in row["options"]
        groups[key][row["group_id"]].append(selected == target)

    for row in rows:
        selected = decisions[row["ordinal"]]
        origin = "synthetic" if row["source"].endswith(" synthetic") else "supplier"
        keys = (row["kind"], f'{origin}:{row["kind"]}', f'{row["version"]}:{row["kind"]}')
        for key in keys:
            record(key, row, selected)
        if row["kind"] == "feature":
            class_ok = classes.get((row["id"], row["version"], row["locale"])) == row["class_id"]
            for prefix in (origin, row["version"], "overall"):
                record(f"{prefix}:end_to_end_feature", row, selected if class_ok else None)
                if class_ok:
                    record(f"{prefix}:feature_given_correct_class", row, selected)
    for key, counts in metrics.items():
        counts["group_weighted_correctness"] = sum(sum(hits) / len(hits) for hits in groups[key].values()) / len(groups[key])
        counts["groups"] = len(groups[key])
        counts["precision"] = counts["true_positive"] / counts["filled"] if counts["filled"] else None
        counts["recall"] = counts["true_positive"] / counts["eligible"] if counts["eligible"] else None
    return dict(metrics)


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=True) + "\n")
    temporary.replace(path)


def evaluate(model, rows, size, use_base=False):
    start = monotonic()
    context = model.model.disable_adapter() if use_base and model.model != model.base else nullcontext()
    with context:
        predictions = infer(model, rows, size)
    return {"seconds": monotonic() - start, "metrics": summarize(rows, predictions),
            "predictions": [predictions[row["ordinal"]] for row in rows]}


def configured_path(value):
    path = Path(value)
    return path if path.exists() else Path("../..") / path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if memory := config.get("gpu_headroom_mib"):
        wait_for_gpu(memory, config["gpu_wait_seconds"])
    checkpoint = ARTIFACTS / config["id"]
    checkpoint.mkdir(exist_ok=True)
    seed = config["seed"]
    torch.manual_seed(seed)
    rng = Random(seed)
    reference = config["models"][0]
    model_path = configured_path(reference["download_path"])
    verify_model_files(model_path, reference["files"])
    adapter = configured_path(config["adapter"]) if config.get("adapter") else None
    if expected := config.get("adapter_sha256"):
        with (adapter / "adapter_model.safetensors").open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError("Starting adapter changed after the run was configured")
    model = ChoiceModel(model_path, adapter, training=config["steps"] > 0)
    def encoded(split):
        rows = read_rows(split + ".jsonl")
        for ordinal, row in enumerate(rows):
            row["ordinal"] = ordinal
            row["tokens"] = model.encode(row["prompt"])
        return rows

    panel = encoded(config["panel"])
    extra = encoded(config["extra_panel"]) if config.get("extra_panel") else []
    if extra:
        with (ARTIFACTS / (config["extra_panel"] + ".jsonl")).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != config["extra_panel_sha256"]:
                raise ValueError("Extra development panel changed")
    with (ARTIFACTS / (config["panel"] + ".jsonl")).open("rb") as stream:
        panel_sha256 = file_digest(stream, "sha256").hexdigest()
    if panel_sha256 != config["panel_sha256"]:
        raise ValueError("Panel changed after the run was configured")
    result = {"config": config["id"], "panel": config["panel"], "panel_cases": len(panel),
              "panel_sha256": panel_sha256, "model_revision": reference["revision"],
              "model_files": reference["files"], "evaluations": {}}
    result["retrieval_baseline"] = summarize(panel, {row["ordinal"]: CLASS_CHOICES[0] for row in panel})
    out = checkpoint / "metrics.json"
    if config.get("reuse_base"):
        prior = json.loads(configured_path(config["reuse_base"]).read_text())
        if any(prior[key] != result[key] for key in ("panel", "panel_sha256", "panel_cases",
                                                     "model_revision", "model_files")):
            raise ValueError("Incompatible baseline panel")
        result["evaluations"]["base"] = prior["evaluations"]["base"]
    else:
        result["evaluations"]["base"] = evaluate(model, panel, config["evaluation_batch_size"], use_base=True)
    if extra:
        result["extra_evaluations"] = {"base": evaluate(model, extra, config["evaluation_batch_size"], use_base=True)}
        if adapter:
            result["extra_evaluations"]["starting_adapter"] = evaluate(model, extra, config["evaluation_batch_size"])
    write(out, result)
    baseline = result["evaluations"]["base"]["metrics"]
    print("Base", {k: (v["correct"], v["cases"]) for k, v in baseline.items()}, flush=True)
    if config["steps"] == 0:
        if config.get("adapter"):
            result["evaluations"]["adapter"] = evaluate(model, panel, config["evaluation_batch_size"])
            write(out, result)
        return
    train_split = config.get("train_split", "train")
    with (ARTIFACTS / (train_split + ".jsonl")).open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != config["train_sha256"]:
            raise ValueError("Training dataset changed after the run was configured")
    train = encoded(train_split)
    only = config.get("train_kind")
    if only:
        train = [row for row in train if row["kind"] == only]
    if max_tokens := config.get("max_train_tokens"):
        train = [row for row in train if len(row["tokens"]) <= max_tokens]
    print(f"Training on {len(train)} decisions; median tokens {sorted(len(row['tokens']) for row in train)[len(train)//2]}", flush=True)
    optimizer = torch.optim.AdamW((p for p in model.model.parameters() if p.requires_grad),
                                  lr=config["learning_rate"], fused=True)
    unknown_weight = config.get("unknown_loss_weight")
    weights = None
    if unknown_weight is not None:
        if not 0 < unknown_weight <= 1:
            raise ValueError("Unknown loss weight must be in (0, 1]")
        weights = torch.ones(len(ALPHABET), device=model.device)
        weights[-1] = unknown_weight
    step, losses = 0, []
    observed_groups = set()
    train_start = monotonic()
    model.model.train()
    microbatch_size = config.get("microbatch_size", config["batch_size"])
    while step < config["steps"]:
        for batch in batches(train, config["batch_size"], rng=rng):
            optimizer.zero_grad(set_to_none=True)
            observed_groups.update(row["group_id"] for row in batch)
            targets = torch.tensor([ALPHABET.index(row["answer"]) for row in batch], device=model.device)
            normalizer = len(batch) if weights is None else weights[targets].sum()
            batch_loss = 0.
            for index in range(0, len(batch), microbatch_size):
                microbatch = batch[index:index + microbatch_size]
                tokens = [row["tokens"] for row in microbatch]
                widths = [len(row["options"]) for row in microbatch]
                if config.get("recompute"):
                    logits = recompute(model.logits, tokens, widths, use_reentrant=False)
                else:
                    logits = model.logits(tokens, widths)
                expected = targets[index:index + microbatch_size]
                loss = cross_entropy(logits, expected, weight=weights, reduction="sum") / normalizer
                loss.backward()
                batch_loss += loss.item()
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
            optimizer.step()
            step += 1
            losses.append(batch_loss)
            if step % 20 == 0:
                print(f"step={step} loss={sum(losses[-20:])/len(losses[-20:]):.5f} "
                      f"elapsed={monotonic()-train_start:.1f}s", flush=True)
            if step in config["checkpoints"] or step == config["steps"]:
                saved = checkpoint / f"step-{step:04d}"
                model.model.save_pretrained(saved)
                evaluation = evaluate(model, panel, config["evaluation_batch_size"])
                evaluation.update(training_seconds=monotonic()-train_start,
                                  recent_training_loss=sum(losses[-20:])/len(losses[-20:]),
                                  peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                                  unique_training_groups=len(observed_groups))
                result["evaluations"][saved.name] = evaluation
                if extra:
                    extra_evaluation = evaluate(model, extra, config["evaluation_batch_size"])
                    result["extra_evaluations"][saved.name] = extra_evaluation
                    primary = extra_evaluation["metrics"].get("class", extra_evaluation["metrics"].get("feature"))
                    print("Extra development", saved.name, primary["correct"], "/", primary["cases"], flush=True)
                write(out, result)
                print(saved.name, {k: (v["correct"], v["cases"]) for k, v in evaluation["metrics"].items() if k in ("class","feature","overall:end_to_end_feature")},
                      flush=True)
                model.model.train()
            if step == config["steps"]:
                break


if __name__ == "__main__":
    main()
