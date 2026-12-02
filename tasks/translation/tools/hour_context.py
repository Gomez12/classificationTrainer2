"""Measure the use of context and terminology in the second Teacher session."""

import argparse
import csv
import re
from time import perf_counter

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from context_check import audit, cases
from experiment import (ROOT, TASK, digest, evaluate, normalize, read_json, read_rows,
                        torch, verified_checkpoint, verify_models, write_json)
from hour import SESSION, report, trained_checkpoint

GOLDEN = TASK / "datasets/checkdata/goldensynthetic"


def glossary_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        groups = {row["group"]: row for row in csv.DictReader(stream, delimiter="\t")}
    for row in read_rows(path):
        group = groups[row["group"]]
        source = group[f'{row["sourcelanguage"]}_term']
        target = group[f'{row["targetlanguage"]}_term']
        yield {**row, "source_term": source, "target_term": target}


def glossary_score(outputs):
    for row in outputs:
        target = normalize(row["target_term"])
        text = normalize(row["translation"])
        row["preferred_term_used"] = bool(re.search(rf"(?<!\w){re.escape(target)}(?!\w)", text))
    return {**report(outputs), "preferred_term_used": sum(r["preferred_term_used"] for r in outputs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("context", "glossary"))
    parser.add_argument("--candidate", choices=("terminology", "fidelity"), default="terminology")
    args = parser.parse_args()
    started = perf_counter()
    config = TASK / "experiments/configs/lfm3-1.7b.json"
    ref = read_json(config)
    verify_models([ref])
    folder = ROOT / ref["download_path"]
    for name, expected in ref["files"].items():
        if digest(folder / name) != expected:
            raise ValueError(f"Model artifact changed: {name}")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        folder, trust_remote_code=True, local_files_only=True, use_safetensors=True,
        dtype=torch.bfloat16, device_map={"": "cuda"}).eval()
    panel = GOLDEN / f"hour-{args.stage}-v1.tsv"
    model = PeftModel.from_pretrained(base, trained_checkpoint(args.candidate), adapter_name=args.candidate).eval()
    if args.stage == "context":
        rows = list(cases(panel))
        model.load_adapter(verified_checkpoint("expanded"), adapter_name="expanded")
        model.set_adapter("expanded")
        arms = {"expanded": evaluate(model, tokenizer, rows)}
        model.set_adapter(args.candidate)
        arms[args.candidate] = evaluate(model, tokenizer, rows)
        arms["empty_context"] = evaluate(model, tokenizer, [{**row, "context": ""} for row in rows])
        score = audit
    else:
        rows = list(glossary_rows(panel))
        hinted = [{**row, "context": (row["context"] + f' Preferred translation of "{row["source_term"]}" '
                                     f'is "{row["target_term"]}".')} for row in rows]
        arms = {"plain_context": evaluate(model, tokenizer, rows),
                "terminology_hint": evaluate(model, tokenizer, hinted)}
        score = glossary_score
    metrics = {name: score(values) for name, values in arms.items()}
    write_json(SESSION / f"{args.stage}-outputs.json", arms)
    write_json(SESSION / f"{args.stage}.json", {
        "stage": args.stage, "candidate": args.candidate, "model": ref["id"], "results": metrics,
        "training": None, "inputs": {p.relative_to(ROOT).as_posix(): digest(p)
                                     for p in (config, panel, TASK / "tools/hour_context.py")},
        "seconds": perf_counter() - started, "gpu": torch.cuda.get_device_name(),
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
    })
    for name, values in metrics.items():
        print(name, {key: value for key, value in values.items() if key != "directions"}, flush=True)


if __name__ == "__main__":
    main()
