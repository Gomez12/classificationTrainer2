"""Check the locked model on full multiline requests and literal placeholders."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from peft import PeftModel

from experiment import ROOT, TASK, digest, evaluate, read_json, read_rows, torch, verified_checkpoint, write_json
from five_model import load
from five_translation import SESSION, balanced_subset, verified_stage
from hour_long import PANEL, by_line, metrics


FRESH = TASK / "datasets/checkdata/goldensynthetic/five-format-transfer-v1.tsv"


def run(config, checkpoint, rows, linewise=False):
    _, tokenizer, base = load(config)
    model = PeftModel.from_pretrained(base, checkpoint).eval()
    return by_line(model, tokenizer, rows) if linewise else evaluate(model, tokenizer, rows, max_new_tokens=240)


def formats_on_fresh_text(config, checkpoint, rows):
    _, tokenizer, base = load(config)
    model = PeftModel.from_pretrained(base, checkpoint).eval()
    return {
        "candidate": by_line(model, tokenizer, rows, include_previous=False),
        "candidate_full_text": evaluate(model, tokenizer, rows, max_new_tokens=240),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--linewise", action="store_true")
    modes.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    started = perf_counter()
    stage = "final-format-transfer" if args.fresh else "final-format-linewise" if args.linewise else "final-format-regression"
    panel = FRESH if args.fresh else PANEL
    destination = SESSION / f"{stage}.json"
    if destination.exists():
        raise ValueError("The format regression has already been measured")
    deadline = datetime.fromisoformat(read_json(SESSION / "window.json")["end"])
    if (deadline - datetime.now(timezone.utc)).total_seconds() < 300:
        raise ValueError("Insufficient time for the multiline regression")
    lock = read_json(SESSION / "confirmation-lock.json")
    candidate = lock["candidate"]
    receipt = read_json(SESSION / f"{candidate}.json")
    if receipt["training"]["files"] != lock["adapter"]:
        raise ValueError("The diagnostic adapter differs from the confirmation lock")
    config_folder = TASK / "experiments/configs"
    selected = next(path for path in config_folder.glob("lfm3-*.json") if read_json(path)["id"] == lock["model"])
    reference = config_folder / "lfm3-1.7b.json"
    rows = [
        {**row, "text": row["text"].replace("\\n", "\n"), "reference": row["reference"].replace("\\n", "\n")}
        for row in balanced_subset(list(read_rows(panel)))
    ]
    if args.linewise:
        saved = SESSION / "final-format-regression.json"
        prior = read_json(saved)
        if prior["parent"] != candidate or prior["inputs"][PANEL.relative_to(ROOT).as_posix()] != digest(PANEL):
            raise ValueError("The archived multiline comparison uses different inputs")
        archived = read_json(SESSION / "final-format-regression-outputs.json")[PANEL.stem]
        arms = {"candidate": run(selected, verified_stage(candidate), rows, linewise=True),
                "candidate_full_text": archived["candidate"], "expanded": archived["expanded"]}
    elif args.fresh:
        arms = formats_on_fresh_text(selected, verified_stage(candidate), rows)
        torch.cuda.empty_cache()
        arms["expanded"] = run(reference, verified_checkpoint("expanded"), rows)
    else:
        arms = {"candidate": run(selected, verified_stage(candidate), rows)}
        torch.cuda.empty_cache()
        arms["expanded"] = run(reference, verified_checkpoint("expanded"), rows)
    scores = {arm: metrics(results) for arm, results in arms.items()}
    write_json(SESSION / f"{stage}-outputs.json", {panel.stem: arms})
    write_json(destination, {
        "stage": stage, "parent": candidate, "model": lock["model"], "training": None,
        "results": {panel.stem: scores}, "seconds": perf_counter() - started,
        "gpu": torch.cuda.get_device_name(), "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
        "inputs": {path.relative_to(ROOT).as_posix(): digest(path) for path in
                   (panel, selected, reference, Path(__file__), TASK / "tools/hour_long.py")},
    })
    for arm, score in scores.items():
        print(arm, {key: value for key, value in score.items() if key != "directions"}, flush=True)


if __name__ == "__main__":
    main()
