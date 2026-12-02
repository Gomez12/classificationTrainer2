"""Run a bounded, paired CUDA comparison for the full half-hour session."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from difflib import SequenceMatcher
from time import perf_counter

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiment import (ROOT, TASK, critical, digest, evaluate, normalize, prompt, read_json,
                        read_rows, summarize, torch, train, verified_checkpoint, verify_models, write_json)

SESSION = TASK / "assets/sessions/teacher-translation-full30-20261202"
EARLIER = TASK / "assets/sessions/teacher-translation-1h-20261202"


def originals(path):
    with path.open(encoding="utf-8", newline="") as stream:
        languages = {row["group"]: row["source"] for row in csv.DictReader(stream, delimiter="\t")}
    return [row for row in read_rows(path) if row["sourcelanguage"] == languages[row["group"]]]


@torch.inference_mode()
def beam(model, tokenizer, rows):
    result = []
    for row in rows:
        inputs = tokenizer(prompt(tokenizer, row), add_special_tokens=False, return_tensors="pt").to("cuda")
        output = model.generate(**inputs, max_new_tokens=100, num_beams=4, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id, use_cache=True)
        translation = tokenizer.decode(output[0, inputs.input_ids.shape[-1]:], skip_special_tokens=True).strip()
        actual, expected = normalize(translation), normalize(row["reference"])
        result.append({**row, "translation": translation, "exact": actual == expected,
                       "character_similarity": SequenceMatcher(None, expected, actual, autojunk=False).ratio(),
                       "critical_preserved": critical(translation) == critical(row["text"])})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["decode", "adapt", "prompts", "brief", "cycle", "contrast", "confirm", "regression", "abbreviation", "templates"])
    parser.add_argument("--variant", choices=["greedy", "beam", "example", "direct"], default="greedy")
    parser.add_argument("--adapter", choices=["adapt", "brief", "contrast", "expanded"], default="adapt")
    parser.add_argument("--training-seconds", type=int, default=420)
    args = parser.parse_args()
    started = perf_counter()
    window = read_json(SESSION / "window.json")
    deadline = datetime.fromisoformat(window["end"])
    if datetime.now(timezone.utc) >= deadline:
        raise ValueError("Session window has ended")
    frozen = read_json(SESSION / "inputs-frozen.json")
    for name, checksum in frozen.items():
        if digest(SESSION / name) != checksum:
            raise ValueError(f"Frozen source artifact changed: {name}")
    torch.manual_seed(31)
    config = TASK / "experiments/configs/lfm3-1.7b.json"
    ref = read_json(config)
    verify_models([ref])
    model_path = ROOT / ref["download_path"]
    for file, checksum in ref["files"].items():
        if digest(model_path / file) != checksum:
            raise ValueError(f"Model artifact changed: {file}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True, use_safetensors=True,
        dtype=torch.bfloat16, device_map={"": "cuda"}).eval()
    panel = SESSION / "source-confirm.tsv" if args.stage == "confirm" else EARLIER / "source-check.tsv"
    rows = originals(panel)
    if args.stage == "regression":
        panel = TASK / "datasets/checkdata/goldensynthetic/hour-brevity-v1.tsv"
        rows = list(read_rows(panel, "confirmation"))
    if args.stage == "abbreviation":
        panel = SESSION / "source-abbreviation.tsv"
        rows = originals(panel)
    if args.stage == "templates":
        panel = TASK / "datasets/checkdata/goldensynthetic/full30-template-v1.tsv"
        rows = list(read_rows(panel))
    inputs = [config, panel, TASK / "tools/full30.py", TASK / "tools/experiment.py"]
    training = None
    arms = {}
    if args.stage == "cycle":
        from full30_cycle import select_cycle

        base = PeftModel.from_pretrained(base, verified_checkpoint("expanded")).eval()
        past = [
            ("expanded", "decode", "expanded"),
            ("adapt", "adapt", "source_adapter"),
            ("brief", "brief", "source_adapter"),
        ]
        for key, stage, arm in past:
            path = SESSION / f"{stage}-outputs.json"
            inputs.append(path)
            arms[key] = read_json(path)[arm]
            if [{field: item[field] for field in ("group", "text", "sourcelanguage", "targetlanguage")}
                    for item in arms[key]] != [{field: row[field] for field in
                     ("group", "text", "sourcelanguage", "targetlanguage")} for row in rows]:
                raise ValueError("Cached candidates are from different requests")
        arms["cycle"], changes = select_cycle(base, tokenizer, arms)
        write_json(SESSION / "cycle-selections.json", changes)
    elif args.stage in {"adapt", "brief", "contrast"}:
        synthetic = TASK / "datasets/syntheticdata"
        files = [synthetic / name for name in ("technical-v1.tsv", "technical-expansion-v1.tsv")]
        files += [SESSION / "source-train.tsv", EARLIER / "source-train.tsv"]
        if args.stage == "brief":
            files += [SESSION / "source-brief.tsv",
                      synthetic / "hour-catalog-v1.tsv"]
        if args.stage == "contrast":
            files.append(synthetic / "full30-contrasts-v1.tsv")
        inputs.extend(files)
        replay = [row for path in files[:2] for row in read_rows(path)]
        ground = [row for path in files[2:] for row in read_rows(path)]
        if {row["group"] for row in original_panels()} & {row["group"] for row in ground}:
            raise ValueError("Training and evaluation groups overlap")
        remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
        if remaining < 150:
            raise ValueError("Insufficient time to train and evaluate")
        starting = checkpoint_folder("adapt") if args.stage == "brief" else "expanded"
        if args.stage == "contrast":
            supplier = [row for path in files[2:4] for row in read_rows(path)]
            contrasts = list(read_rows(files[-1]))
            curriculum = replay + supplier + contrasts * 2
        else:
            curriculum = replay + ground * (2 if args.stage == "brief" else 3)
        base, training = train(base, tokenizer, curriculum,
                               perf_counter() + min(remaining - 100, args.training_seconds),
                               2, SESSION / f"lora-{args.stage}", initial=starting)
        arms["source_adapter"] = evaluate(base, tokenizer, rows)
    else:
        base = PeftModel.from_pretrained(base, verified_checkpoint("expanded"), adapter_name="expanded").eval()
        arms["expanded"] = evaluate(base, tokenizer, rows)
        if args.stage in {"regression", "abbreviation"}:
            from full30_short import expand_short

            expanded_rows = [{**row, "text": expand_short(row)} for row in rows]
            normalized = evaluate(base, tokenizer, expanded_rows)
            arms["expanded_normalized"] = [
                {**out, "model_text": out["text"], "text": row["text"]}
                for out, row in zip(normalized, rows, strict=True)
            ]
        if args.stage == "decode":
            arms["beam"] = beam(base, tokenizer, rows)
        elif args.stage != "abbreviation":
            from full30_prompt import direct_prompt, example_prompt

            if args.adapter != "expanded":
                base.load_adapter(checkpoint_folder(args.adapter), adapter_name="source")
                base.set_adapter("source")
            if args.stage == "prompts" or args.variant == "example":
                examples = [SESSION / "source-train.tsv", SESSION / "source-brief.tsv"]
                inputs.extend(examples)
                demonstrated = example_prompt([row for path in examples for row in read_rows(path)])
            selection = {"greedy": prompt, "direct": direct_prompt}
            if args.stage == "prompts":
                arms["example"] = evaluate(base, tokenizer, rows, prompt_builder=demonstrated)
                arms["direct"] = evaluate(base, tokenizer, rows, prompt_builder=direct_prompt)
            elif args.variant == "beam":
                arms["source_adapter"] = beam(base, tokenizer, rows)
            else:
                selected = demonstrated if args.variant == "example" else selection[args.variant]
                arms["source_adapter"] = evaluate(base, tokenizer, rows, prompt_builder=selected)
            if args.stage == "templates":
                from hour import copy_prompt, trained_checkpoint

                base.load_adapter(trained_checkpoint("terminology"), adapter_name="placeholder")
                base.set_adapter("placeholder")
                arms["placeholder_reference"] = evaluate(base, tokenizer, rows, prompt_builder=copy_prompt)
    stats = {key: summarize(items) for key, items in arms.items()}
    write_json(SESSION / f"{args.stage}-outputs.json", arms)
    write_json(SESSION / f"{args.stage}.json", {"stage": args.stage, "variant": args.variant, "adapter": args.adapter,
               "model": ref["id"], "training": training, "results": stats,
               "inputs": {p.relative_to(ROOT).as_posix(): digest(p) for p in inputs},
               "seconds": perf_counter() - started, "gpu": torch.cuda.get_device_name(),
               "peak_gpu_bytes": torch.cuda.max_memory_allocated()})
    for arm, result in stats.items():
        print(arm, {key: value for key, value in result.items() if key != "directions"}, flush=True)


def checkpoint_folder(stage):
    checkpoint = read_json(SESSION / f"{stage}.json")["training"]
    folder = ROOT / checkpoint["checkpoint"]
    for name, expected in checkpoint["files"].items():
        if digest(folder / name) != expected:
            raise ValueError(f"Adapter artifact changed: {name}")
    return folder


def original_panels():
    return originals(EARLIER / "source-check.tsv") + originals(SESSION / "source-confirm.tsv")


if __name__ == "__main__":
    main()
