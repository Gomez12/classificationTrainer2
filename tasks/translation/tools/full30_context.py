"""Measure disambiguation on newly frozen words."""

import argparse
from collections import Counter
import re
from datetime import datetime, timezone
from time import perf_counter

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from context_check import audit, cases
from experiment import INSTRUCTION, ROOT, TASK, digest, evaluate, normalize, read_json, torch, verified_checkpoint, verify_models, write_json
from full30 import SESSION, checkpoint_folder


def audit_sentence(rows):
    paired = {}
    counts = Counter()
    for row in rows:
        expected = {normalize(term) for term in row["accepted_terms"]}
        output = normalize(row["translation"])
        row["accepted"] = any(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", output) for term in expected)
        counts.update(requests=1, accepted=row["accepted"])
        key = (row["sourcelanguage"], row["targetlanguage"], row["text"])
        paired.setdefault(key, []).append((expected, row["accepted"]))
    for (first, first_ok), (second, second_ok) in paired.values():
        if first.isdisjoint(second):
            counts.update(disjoint_pairs=1, both_senses_correct=first_ok and second_ok)
    return dict(counts)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("candidate", choices=("adapt", "brief", "contrast"))
    variant = args.add_mutually_exclusive_group()
    variant.add_argument("--transfer", action="store_true")
    variant.add_argument("--cue", action="store_true")
    parsed = args.parse_args()
    candidate = parsed.candidate
    stage = "context-cue" if parsed.cue else "context-transfer" if parsed.transfer else "context"
    started = perf_counter()
    window = read_json(SESSION / "window.json")
    if (datetime.fromisoformat(window["end"]) - datetime.now(timezone.utc)).total_seconds() < 100:
        raise ValueError("Insufficient time for the contrast panel")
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
    model = PeftModel.from_pretrained(base, verified_checkpoint("expanded"), adapter_name="expanded").eval()
    panel = TASK / f"datasets/checkdata/goldensynthetic/full30-{stage}-v1.tsv"
    rows = list(cases(panel))
    arms = {"expanded": evaluate(model, tokenizer, rows)}
    model.load_adapter(checkpoint_folder(candidate), adapter_name=candidate)
    model.set_adapter(candidate)
    arms[candidate] = evaluate(model, tokenizer, rows)
    if parsed.cue:
        from full30_prompt import payload

        def focus(tokenizer, row):
            instruction = (f"{INSTRUCTION} For ambiguous wording, choose the meaning indicated by the context. "
                           "Translate every part of the source sentence. Do not translate or repeat the context.")
            return tokenizer.apply_chat_template(
                [{"role": "system", "content": instruction}, {"role": "user", "content": payload(row)}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
        arms["sense_cue"] = evaluate(model, tokenizer, rows, prompt_builder=focus)
    else:
        arms["empty_context"] = evaluate(model, tokenizer, [{**row, "context": ""} for row in rows])
    score = audit_sentence if parsed.transfer or parsed.cue else audit
    scores = {arm: score(outputs) for arm, outputs in arms.items()}
    write_json(SESSION / f"{stage}-outputs.json", arms)
    write_json(SESSION / f"{stage}.json", {"stage": stage, "candidate": candidate, "results": scores,
               "model": ref["id"], "training": None, "seconds": perf_counter() - started,
               "inputs": {panel.relative_to(ROOT).as_posix(): digest(panel)},
               "gpu": torch.cuda.get_device_name(), "peak_gpu_bytes": torch.cuda.max_memory_allocated()})
    print(scores, flush=True)


if __name__ == "__main__":
    main()
