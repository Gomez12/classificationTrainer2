"""Run one bounded CUDA training or matched evaluation for the five-hour session."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiment import (ROOT, TASK, digest, evaluate, read_json, read_rows, summarize, torch,
                        train, verified_checkpoint, verify_models, write_json)
from full30 import originals

SESSION = TASK / "assets/sessions/teacher-translation-5h-20261202"
HISTORY = TASK / "assets/sessions/teacher-translation-full30-20261202"


def verified_stage(name):
    receipt = read_json(SESSION / f"{name}.json")["training"]
    path = ROOT / receipt["checkpoint"]
    for name, expected in receipt["files"].items():
        if digest(path / name) != expected:
            raise ValueError(f"Changed adapter artifact: {name}")
    return path


def balanced_subset(rows):
    return [row for index, row in enumerate(rows) if (index % 12 - (index // 12) * 3) % 12 < 3]


def panel_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        columns = csv.DictReader(stream, delimiter="\t").fieldnames
    return originals(path) if "source" in columns else balanced_subset(list(read_rows(path)))


def fit_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if "sourcelanguage" in reader.fieldnames:
            for row in reader:
                if row["sourcelanguage"] == row["targetlanguage"] or not row["text"] or not row["reference"]:
                    raise ValueError(f"Invalid bilingual row: {row['group']}")
                yield row
                yield {**row, "sourcelanguage": row["targetlanguage"], "targetlanguage": row["sourcelanguage"],
                       "text": row["reference"], "reference": row["text"]}
            return
    yield from read_rows(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--fit", type=Path, action="append", default=[])
    parser.add_argument("--panel", type=Path, action="append", required=True)
    parser.add_argument("--parent", default="expanded")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seconds", type=int, default=650)
    parser.add_argument("--batch-size", type=int, choices=(4, 8, 16, 24), default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    args = parser.parse_args()
    if not args.name.replace("-", "").isalnum() or (SESSION / f"{args.name}.json").exists():
        raise ValueError("Specify a new stage identifier")
    started = perf_counter()
    deadline = datetime.fromisoformat(read_json(SESSION / "window.json")["end"])
    available = (deadline - datetime.now(timezone.utc)).total_seconds()
    if available < 120:
        raise ValueError("Insufficient time for a bounded run")
    paths = [path.resolve() for path in (*args.fit, *args.panel)]
    if any(not path.is_relative_to(TASK) for path in paths):
        raise ValueError("All experiment data must be task-local")
    panels = {path.stem: panel_rows(path) for path in args.panel}
    if not all(panels.values()):
        raise ValueError("Each evaluation panel requires entries")
    data = [row for path in args.fit for row in fit_rows(path)]
    if {row["group"] for row in data} & {row["group"] for rows in panels.values() for row in rows}:
        raise ValueError("Evaluation groups intersect training")
    torch.manual_seed(31)
    config = TASK / "experiments/configs/lfm3-1.7b.json"
    reference = read_json(config)
    verify_models([reference])
    folder = ROOT / reference["download_path"]
    for file, expected in reference["files"].items():
        if digest(folder / file) != expected:
            raise ValueError(f"Changed model artifact: {file}")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        folder, trust_remote_code=True, local_files_only=True, use_safetensors=True,
        dtype=torch.bfloat16, device_map={"": "cuda"}).eval()
    checkpoint = verified_checkpoint("expanded") if args.parent == "expanded" else verified_stage(args.parent)
    if data:
        available = (deadline - datetime.now(timezone.utc)).total_seconds()
        cutoff = perf_counter() + min(args.seconds, available - 110)
        output = SESSION / f"lora-{args.name}"
        if args.batch_size > 4:
            from five_train import fit

            model, training = fit(base, tokenizer, data, cutoff, args.epochs, output, checkpoint,
                                  args.batch_size, args.learning_rate)
        else:
            model, training = train(base, tokenizer, data, cutoff, args.epochs, output, initial=checkpoint)
    else:
        model = PeftModel.from_pretrained(base, checkpoint, adapter_name="candidate").eval()
        training = None
    predictions = {}
    results = {}
    for name, rows in panels.items():
        predictions[name] = {"candidate": evaluate(model, tokenizer, rows, max_new_tokens=140)}
    model.load_adapter(verified_checkpoint("expanded"), adapter_name="expanded")
    model.set_adapter("expanded")
    for name, rows in panels.items():
        predictions[name]["expanded"] = evaluate(model, tokenizer, rows, max_new_tokens=140)
        results[name] = {arm: summarize(data) for arm, data in predictions[name].items()}
    write_json(SESSION / f"{args.name}-outputs.json", predictions)
    write_json(SESSION / f"{args.name}.json", {
        "stage": args.name, "parent": args.parent, "training": training, "results": results,
        "model": reference["id"], "seconds": perf_counter() - started,
        "fit_files": [p.resolve().relative_to(ROOT).as_posix() for p in args.fit],
        "inputs": {path.relative_to(ROOT).as_posix(): digest(path) for path in (*paths, config, Path(__file__))},
        "gpu": torch.cuda.get_device_name(), "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
    })
    for name, arms in results.items():
        print(name, {arm: {k: v for k, v in score.items() if k != "directions"}
                     for arm, score in arms.items()}, flush=True)


if __name__ == "__main__":
    main()
