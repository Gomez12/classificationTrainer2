"""Run one bounded, matched translation experiment on CUDA."""

import argparse
from collections import Counter
import csv
from difflib import SequenceMatcher
from itertools import permutations
import json
from pathlib import Path
from random import Random
import re
from statistics import mean
from time import perf_counter
import unicodedata

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from framework.methodology.state import ROOT, VERSION, digest, read_json, write_json
from framework.training.governance import verify_models

TASK = ROOT / "tasks/translation"
SESSION = TASK / "assets/sessions/teacher-translation-30m-20261202"
LANGUAGES = {"nl": "Dutch", "fr": "French", "en": "English", "de": "German"}
INSTRUCTION = ("Translate the supplied text into the requested target language. Use context to choose terminology. "
               "Preserve meaning, numbers, units, identifiers and placeholders. Output only the translation.")


def read_rows(path, split=None):
    with path.open(encoding="utf-8", newline="") as stream:
        groups = list(csv.DictReader(stream, delimiter="\t"))
    for row in groups:
        if split is not None and row["split"] != split:
            continue
        for source, target in permutations(LANGUAGES, 2):
            yield {"group": row["group"], "context": row["context"], "sourcelanguage": source,
                   "targetlanguage": target, "text": row[source], "reference": row[target]}


def prompt(tokenizer, row):
    fields = {key: row[key] for key in ("sourcelanguage", "targetlanguage", "context", "text")}
    for key in ("sourcelanguage", "targetlanguage"):
        fields[key] = LANGUAGES[fields[key]]
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": INSTRUCTION},
         {"role": "user", "content": json.dumps(fields, ensure_ascii=False)}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split()).strip(" .!?…")


def critical(text):
    return Counter(re.findall(r"\{[^{}]+\}|\b[A-Z]+\d+\b|\d+(?:[.,]\d+)?", text))


@torch.inference_mode()
def evaluate(model, tokenizer, rows, prompt_builder=prompt, max_new_tokens=80):
    records = []
    for row in rows:
        encoded = tokenizer(prompt_builder(tokenizer, row), add_special_tokens=False, return_tensors="pt").to("cuda")
        result = model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                                pad_token_id=tokenizer.eos_token_id)
        output = tokenizer.decode(result[0, encoded.input_ids.shape[-1]:], skip_special_tokens=True).strip()
        actual, expected = normalize(output), normalize(row["reference"])
        records.append({**row, "translation": output, "exact": actual == expected,
                        "character_similarity": SequenceMatcher(None, expected, actual, autojunk=False).ratio(),
                        "critical_preserved": critical(output) == critical(row["text"])})
    return records


def summarize(records):
    directions = {}
    for source, target in permutations(LANGUAGES, 2):
        group = [r for r in records if (r["sourcelanguage"], r["targetlanguage"]) == (source, target)]
        directions[f"{source}-{target}"] = {
            "count": len(group), "exact": sum(r["exact"] for r in group),
            "mean_character_similarity": mean(r["character_similarity"] for r in group) if group else None,
            "critical_failures": sum(not r["critical_preserved"] for r in group),
        }
    return {"count": len(records), "exact": sum(r["exact"] for r in records),
            "mean_character_similarity": mean(r["character_similarity"] for r in records),
            "critical_failures": sum(not r["critical_preserved"] for r in records),
            "directions": directions}


def train(model, tokenizer, rows, stop, epochs, checkpoint, initial=None):
    from peft import LoraConfig, PeftModel, get_peft_model

    if initial:
        adapter = initial if isinstance(initial, Path) else verified_checkpoint(initial)
        model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                                               target_modules=["q_proj", "v_proj"]))
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    learning_rate = 3e-5 if initial else 6e-5
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=learning_rate)
    examples = []
    for row in rows:
        prefix = tokenizer(prompt(tokenizer, row), add_special_tokens=False).input_ids
        response = tokenizer(row["reference"], add_special_tokens=False).input_ids + [tokenizer.eos_token_id]
        examples.append((prefix + response, [-100] * len(prefix) + response))
    rng = Random(31)
    losses = []
    exposures = 0
    for _ in range(epochs):
        if perf_counter() >= stop:
            break
        rng.shuffle(examples)
        for index in range(0, len(examples), 4):
            if perf_counter() >= stop:
                break
            batch = examples[index:index + 4]
            width = max(len(ids) for ids, _ in batch)
            ids = torch.tensor([row + [tokenizer.eos_token_id] * (width - len(row)) for row, _ in batch], device="cuda")
            labels = torch.tensor([row + [-100] * (width - len(row)) for _, row in batch], device="cuda")
            mask = torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row, _ in batch], device="cuda")
            optimizer.zero_grad(set_to_none=True)
            output = model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False)
            if not torch.isfinite(output.loss):
                raise RuntimeError("Non-finite training loss")
            output.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(output.loss.item())
            exposures += len(batch)
            if len(losses) % 14 == 0:
                print(f"Update {len(losses)}, last loss {losses[-1]:.3f}", flush=True)
    if not losses:
        raise RuntimeError("No training steps fit the run budget")
    model.save_pretrained(checkpoint)
    return model.eval(), {"updates": len(losses), "exposures": exposures,
                          "epochs_requested": epochs, "groups": len({row["group"] for row in rows}),
                          "seed": 31, "learning_rate": learning_rate, "initial_adapter": initial.relative_to(ROOT).as_posix() if isinstance(initial, Path) else initial, "rank": 8, "batch_size": 4,
                          "first_loss": losses[0], "last_loss": losses[-1],
                          "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
                          "files": {p.name: digest(p) for p in checkpoint.iterdir() if p.is_file()}}


def verified_checkpoint(stage):
    receipt = read_json(SESSION / f"{stage}.json")["training"]
    folder = ROOT / receipt["checkpoint"]
    for file, checksum in receipt["files"].items():
        if digest(folder / file) != checksum:
            raise ValueError(f"Adapter artifact changed: {file}")
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["baseline", "adaptation", "expanded", "catalog", "contrast", "confirmation", "translation-transfer"])
    parser.add_argument("--candidate", choices=["adaptation", "expanded", "catalog"], default="adaptation")
    parser.add_argument("--training-seconds", type=int, default=300)
    args = parser.parse_args()
    start = perf_counter()
    torch.manual_seed(31)
    reference = read_json(TASK / "experiments/configs/lfm3-1.7b.json")
    verify_models([reference])
    model_path = ROOT / reference["download_path"]
    for file, checksum in reference["files"].items():
        if digest(model_path / file) != checksum:
            raise ValueError(f"Model artifact changed: {file}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True, use_safetensors=True,
        dtype=torch.bfloat16, device_map={"": "cuda"},
    ).eval()
    synthetic = TASK / "datasets/syntheticdata/technical-v1.tsv"
    golden = TASK / "datasets/checkdata/goldensynthetic/technical-v1.tsv"
    training_files = [synthetic]
    selected = ("contrast" if args.stage == "translation-transfer" else
                args.candidate if args.stage == "confirmation" else args.stage)
    if selected in {"expanded", "catalog", "contrast"}:
        training_files.append(synthetic.with_name("technical-expansion-v1.tsv"))
    if selected == "catalog":
        training_files.append(SESSION / "catalog-reviewed.tsv")
    if selected == "contrast":
        training_files.append(synthetic.with_name("contrast-v1.tsv"))
    training_rows = [row for path in training_files for row in read_rows(path)]
    if args.stage == "translation-transfer":
        golden = golden.with_name("translation-transfer-v1.tsv")
    selected_split = "confirmation" if args.stage in {"confirmation", "translation-transfer"} else "development"
    rows = list(read_rows(golden, selected_split))
    evaluation_files = [golden]
    if args.stage == "confirmation":
        evaluation_files.append(golden.with_name("prose-v1.tsv"))
        rows.extend(read_rows(evaluation_files[-1], selected_split))
    if {row["group"] for row in training_rows} & {row["group"] for path in evaluation_files for row in read_rows(path)}:
        raise ValueError("Evaluation and training groups overlap")
    training = None
    records = {}
    if args.stage in {"adaptation", "expanded", "catalog", "contrast"}:
        epochs, folder = {"adaptation": (1, "lora"), "expanded": (2, "lora-expanded"),
                          "catalog": (2, "lora-catalog"), "contrast": (1, "lora-contrast")}[args.stage]
        model, training = train(model, tokenizer, training_rows, perf_counter() + args.training_seconds,
                                epochs, SESSION / folder,
                                initial="expanded" if args.stage == "contrast" else None)
    if args.stage == "confirmation":
        from peft import PeftModel

        records["baseline"] = evaluate(model, tokenizer, rows)
        model = PeftModel.from_pretrained(model, verified_checkpoint(args.candidate)).eval()
        records[args.candidate] = evaluate(model, tokenizer, rows)
    elif args.stage == "translation-transfer":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, verified_checkpoint("expanded"), adapter_name="expanded").eval()
        model.load_adapter(verified_checkpoint("contrast"), adapter_name="contrast")
        for arm in ("expanded", "contrast"):
            model.set_adapter(arm)
            records[arm] = evaluate(model, tokenizer, rows)
    else:
        records[args.stage] = evaluate(model, tokenizer, rows)
    results = {name: summarize(values) for name, values in records.items()}
    receipt = {"stage": args.stage, "model": reference["id"], "training": training, "results": results,
               "framework_version": VERSION, "task_version": read_json(TASK / "TASK_STATE.json")["task_version"],
               "inputs": {p.relative_to(ROOT).as_posix(): digest(p) for p in (*training_files, *evaluation_files, Path(__file__))},
               "seconds": perf_counter() - start, "gpu": torch.cuda.get_device_name(),
               "peak_gpu_bytes": torch.cuda.max_memory_allocated()}
    if args.stage == "confirmation":
        prose_groups = {row["group"] for row in read_rows(evaluation_files[-1], selected_split)}
        receipt["panels"] = {
            panel: {name: summarize([row for row in items if (row["group"] in prose_groups) == prose])
                    for name, items in records.items()}
            for panel, prose in (("Technical sentences", False), ("Two-sentence passages", True))
        }
    write_json(SESSION / f"{args.stage}-outputs.json", records)
    write_json(SESSION / f"{args.stage}.json", receipt)
    for name, result in results.items():
        print(name, {key: value for key, value in result.items() if key != "directions"}, flush=True)


if __name__ == "__main__":
    main()
