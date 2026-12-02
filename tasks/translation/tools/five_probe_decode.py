"""Compare a new decoder against archived predictions from the same checkpoint."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from peft import PeftModel

from experiment import ROOT, TASK, digest, read_json, summarize, torch, write_json
from five_beam import evaluate_beam
from five_model import load
from five_translation import SESSION, panel_rows, verified_stage
from full30_context import audit_sentence


REQUEST_FIELDS = ("group", "sourcelanguage", "targetlanguage", "context", "text", "reference")


def verify_rows(rows, archived):
    if len(rows) != len(archived) or any(
        any(current[field] != before[field] for field in REQUEST_FIELDS)
        for current, before in zip(rows, archived, strict=True)
    ):
        raise ValueError("Archived and requested evaluation rows do not match")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--parent", required=True)
    parser.add_argument("--panel", type=Path, action="append", required=True)
    args = parser.parse_args()
    if any(not name.replace("-", "").isalnum() for name in (args.name, args.parent)):
        raise ValueError("Expected measured stage identifiers")
    output = SESSION / f"{args.name}.json"
    if output.exists():
        raise ValueError("Use an unused stage identifier")
    start = perf_counter()
    deadline = datetime.fromisoformat(read_json(SESSION / "window.json")["end"])
    if (deadline - datetime.now(timezone.utc)).total_seconds() < 300:
        raise ValueError("Insufficient time for the decoding probe")

    prior = read_json(SESSION / f"{args.parent}.json")
    prior_predictions = read_json(SESSION / f"{args.parent}-outputs.json")
    config = next(path for path in (TASK / "experiments/configs").glob("lfm3-*.json")
                  if read_json(path)["id"] == prior["model"])
    paths = [path.resolve() for path in args.panel]
    if any(not path.is_relative_to(TASK) for path in paths):
        raise ValueError("Evaluation data must remain inside the task")
    panels = {}
    for path in paths:
        archived = prior_predictions[path.stem]
        if digest(path) != prior["inputs"].get(path.relative_to(ROOT).as_posix()):
            raise ValueError(f"Changed evaluation panel: {path.name}")
        rows = panel_rows(path)
        for outputs in archived.values():
            verify_rows(rows, outputs)
        panels[path.stem] = rows

    reference, tokenizer, base = load(config)
    checkpoint = verified_stage(args.parent)
    model = PeftModel.from_pretrained(base, checkpoint).eval()
    results, predictions, context_checks, times = {}, {}, {}, {}
    for name, rows in panels.items():
        clock = perf_counter()
        translated = evaluate_beam(model, tokenizer, rows, 140)
        times[name] = perf_counter() - clock
        parts = {
            "candidate": translated, "parent_greedy": prior_predictions[name]["candidate"],
            "expanded": prior_predictions[name]["expanded"],
        }
        predictions[name] = parts
        results[name] = {key: summarize(value) for key, value in parts.items()}
        if "accepted_terms" in rows[0]:
            context_checks[name] = {key: audit_sentence(value) for key, value in parts.items()}
    write_json(SESSION / f"{args.name}-outputs.json", predictions)
    write_json(output, {
        "stage": args.name, "parent": args.parent, "training": None, "model": reference["id"],
        "decode": "beam-three-critical-values", "results": results, "context_checks": context_checks,
        "previous_outputs": digest(SESSION / f"{args.parent}-outputs.json"),
        "seconds": perf_counter() - start, "panel_decode_seconds": times,
        "gpu": torch.cuda.get_device_name(), "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
        "inputs": {path.relative_to(ROOT).as_posix(): digest(path) for path in
                   (*paths, config, Path(__file__), TASK / "tools/five_beam.py", TASK / "tools/experiment.py")},
    })
    for name, arms in results.items():
        print(name, {arm: {k: v for k, v in score.items() if k != "directions"} for arm, score in arms.items()},
              flush=True)


if __name__ == "__main__":
    main()
