"""Compare structure-aware line translation with a single full-text forward."""

import argparse
from difflib import SequenceMatcher
from time import perf_counter

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiment import (ROOT, TASK, critical, digest, evaluate, normalize, read_json, read_rows,
                        torch, verify_models, write_json)
from hour import SESSION, copy_prompt, report, trained_checkpoint

PANEL = TASK / "datasets/checkdata/goldensynthetic/hour-long-v1.tsv"


def structure(text):
    return tuple((not line.strip(), line.lstrip().startswith("- ")) for line in text.splitlines())


def by_line(model, tokenizer, rows, include_previous=True):
    requests = []
    documents = []
    for row in rows:
        slots = []
        previous = ""
        for line in row["text"].split("\n"):
            if not line:
                slots.append(("", None))
                continue
            marker = "- " if line.startswith("- ") else ""
            context = row["context"]
            if include_previous and previous:
                context += f"\nPrevious line in the source language: {previous}"
            slots.append((marker, len(requests)))
            requests.append({**row, "text": line.removeprefix(marker), "context": context})
            previous = line
        documents.append(slots)
    outputs = evaluate(model, tokenizer, requests, prompt_builder=copy_prompt)
    result = []
    for row, parts in zip(rows, documents, strict=True):
        text = "\n".join(marker + outputs[index]["translation"] if index is not None else ""
                         for marker, index in parts)
        actual, expected = normalize(text), normalize(row["reference"])
        result.append({**row, "translation": text, "exact": actual == expected,
                       "character_similarity": SequenceMatcher(None, expected, actual, autojunk=False).ratio(),
                       "critical_preserved": critical(text) == critical(row["text"])})
    return result


def metrics(items):
    for row in items:
        row["layout_preserved"] = structure(row["translation"]) == structure(row["text"])
    return {**report(items), "layout_preserved": sum(row["layout_preserved"] for row in items)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=("terminology", "fidelity"), default="terminology")
    args = parser.parse_args()
    started = perf_counter()
    config = TASK / "experiments/configs/lfm3-1.7b.json"
    ref = read_json(config)
    verify_models([ref])
    folder = ROOT / ref["download_path"]
    for file, expected in ref["files"].items():
        if digest(folder / file) != expected:
            raise ValueError(f"Model artifact changed: {file}")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        folder, trust_remote_code=True, local_files_only=True, use_safetensors=True,
        dtype=torch.bfloat16, device_map={"": "cuda"}).eval()
    model = PeftModel.from_pretrained(base, trained_checkpoint(args.candidate)).eval()
    rows = [{**row, "text": row["text"].replace("\\n", "\n"),
             "reference": row["reference"].replace("\\n", "\n")} for row in read_rows(PANEL)]
    arms = {"full_text": evaluate(model, tokenizer, rows, prompt_builder=copy_prompt, max_new_tokens=240),
            "linewise": by_line(model, tokenizer, rows)}
    scores = {arm: metrics(outputs) for arm, outputs in arms.items()}
    write_json(SESSION / "long-outputs.json", arms)
    write_json(SESSION / "long.json", {
        "stage": "long", "candidate": args.candidate, "model": ref["id"], "training": None,
        "results": scores, "inputs": {p.relative_to(ROOT).as_posix(): digest(p)
                                     for p in (config, PANEL, TASK / "tools/hour_long.py")},
        "seconds": perf_counter() - started, "gpu": torch.cuda.get_device_name(),
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
    })
    for arm, score in scores.items():
        print(arm, {key: value for key, value in score.items() if key != "directions"}, flush=True)


if __name__ == "__main__":
    main()
