"""Bounded paired experiments for terminology and placeholder preservation."""

import argparse
from collections import Counter
import csv
from difflib import SequenceMatcher
import json
import re
from time import perf_counter

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiment import (INSTRUCTION, LANGUAGES, ROOT, TASK, critical, digest, evaluate, normalize, prompt,
                        read_json, read_rows, summarize,
                        torch, train, verified_checkpoint, verify_models, write_json)

SESSION = TASK / "assets/sessions/teacher-translation-1h-20261202"
PANEL = TASK / "datasets/checkdata/goldensynthetic/hour-v1.tsv"
BREVITY = PANEL.with_name("hour-brevity-v1.tsv")
PLACEHOLDER = re.compile(r"\{[a-zA-Z_][a-zA-Z_0-9]*\}")
MARKER = re.compile(r"⟦[0-9]+⟧")


def protected(row):
    """Use opaque markers and require exact multiplicity before restoring source tokens."""
    if MARKER.search(row["text"]) or MARKER.search(row["context"]):
        return dict(row), {}
    tokens = {}
    markers = {}
    for item in PLACEHOLDER.findall(row["text"]):
        if item not in tokens:
            marker = f"⟦{len(tokens)}⟧"
            tokens[item] = marker
            markers[marker] = item
    if not tokens:
        return dict(row), {}
    return {**row, "text": PLACEHOLDER.sub(lambda match: tokens[match[0]], row["text"]),
            "context": row["context"] + "\nCopy each ⟦number⟧ marker exactly, including repeated markers."}, markers


def masked_output(model, tokenizer, rows):
    prepared = [protected(row) for row in rows]
    decoded = evaluate(model, tokenizer, [row for row, _ in prepared])
    outputs = []
    for row, generated, (encoded, markers) in zip(rows, decoded, prepared, strict=True):
        result = generated["translation"]
        usable = not markers or (
            Counter(MARKER.findall(result)) == Counter(MARKER.findall(encoded["text"]))
            and not PLACEHOLDER.search(result)
        )
        if usable and markers:
            result = MARKER.sub(lambda match: markers[match[0]], result)
        if not usable:
            result = ""
        expected = normalize(row["reference"])
        actual = normalize(result)
        outputs.append({**row, "translation": result, "marker_failure": not usable,
                        "exact": actual == expected,
                        "character_similarity": SequenceMatcher(None, expected, actual, autojunk=False).ratio(),
                        "critical_preserved": usable and critical(result) == critical(row["text"])})
    return outputs


DEMONSTRATION = {
    "nl": "Open de instellingen voor {device_key} en wijzig {display_key}.",
    "fr": "Ouvrez les paramètres de {device_key} et modifiez {display_key}.",
    "en": "Open the settings for {device_key} and change {display_key}.",
    "de": "Öffnen Sie die Einstellungen für {device_key} und ändern Sie {display_key}.",
}


def copy_prompt(tokenizer, row):
    if not PLACEHOLDER.search(row["text"]):
        return prompt(tokenizer, row)
    source, target = row["sourcelanguage"], row["targetlanguage"]
    payload = {"sourcelanguage": LANGUAGES[source], "targetlanguage": LANGUAGES[target],
               "context": row["context"], "text": row["text"]}
    example = {"text": DEMONSTRATION[source], "translation": DEMONSTRATION[target]}
    instruction = (
        f"{INSTRUCTION} Preserve each placeholder byte for byte, including braces and letter case. "
        f"Example for this direction: {json.dumps(example, ensure_ascii=False)}"
    )
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": instruction},
         {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def via_english(model, tokenizer, rows, reference):
    first = [row for row in rows if row["targetlanguage"] == "en"]
    first_outputs = evaluate(model, tokenizer, first, prompt_builder=copy_prompt)
    bridges = {(row["group"], row["sourcelanguage"]): row["translation"] for row in first_outputs}
    requests = []
    destination = []
    for index, row in enumerate(rows):
        if "en" in (row["sourcelanguage"], row["targetlanguage"]):
            continue
        bridge = bridges[(row["group"], row["sourcelanguage"])]
        if not bridge or critical(bridge) != critical(row["text"]):
            continue
        requests.append({**row, "sourcelanguage": "en", "text": bridge})
        destination.append(index)
    outputs = list(reference)
    if requests:
        translated = evaluate(model, tokenizer, requests, prompt_builder=copy_prompt)
        for index, translated_row in zip(destination, translated, strict=True):
            row = rows[index]
            result = translated_row["translation"]
            if not result or critical(result) != critical(row["text"]):
                continue
            actual, expected = normalize(result), normalize(row["reference"])
            outputs[index] = {**row, "translation": result, "via_english": True,
                              "exact": actual == expected,
                              "character_similarity": SequenceMatcher(None, expected, actual, autojunk=False).ratio(),
                              "critical_preserved": True}
    return outputs


def report(records):
    result = summarize(records)
    eligible = [row for row in records if PLACEHOLDER.search(row["text"])]
    result.update(placeholder_cases=len(eligible), placeholder_exact=sum(
        bool(row["translation"]) and Counter(PLACEHOLDER.findall(row["translation"])) ==
        Counter(PLACEHOLDER.findall(row["text"])) for row in eligible),
                  empty_outputs=sum(not row["translation"] for row in records),
                  pivots_used=sum(row.get("via_english", False) for row in records))
    return result


def trained_checkpoint(stage):
    receipt = read_json(SESSION / f"{stage}.json")["training"]
    folder = ROOT / receipt["checkpoint"]
    for filename, checksum in receipt["files"].items():
        if digest(folder / filename) != checksum:
            raise ValueError(f"Adapter artifact changed: {filename}")
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["markers", "terminology", "copy-prompt", "pivot", "fidelity", "confirmation", "source", "catalog", "catalog-confirm"])
    parser.add_argument("--candidate", choices=["terminology", "fidelity"], default="terminology")
    parser.add_argument("--training-seconds", type=int, default=480)
    args = parser.parse_args()
    start = perf_counter()
    torch.manual_seed(31)
    ref_path = TASK / "experiments/configs/lfm3-1.7b.json"
    ref = read_json(ref_path)
    verify_models([ref])
    folder = ROOT / ref["download_path"]
    for filename, checksum in ref["files"].items():
        if digest(folder / filename) != checksum:
            raise ValueError(f"Model artifact changed: {filename}")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        folder, trust_remote_code=True, local_files_only=True, use_safetensors=True,
        dtype=torch.bfloat16, device_map={"": "cuda"}).eval()
    panel = BREVITY if args.stage in {"catalog", "catalog-confirm"} else PANEL
    split = "confirmation" if args.stage in {"confirmation", "catalog-confirm"} else "development"
    rows = list(read_rows(panel, split))
    inputs = [panel, ref_path, TASK / "tools/experiment.py", TASK / "tools/hour.py"]
    if args.stage == "source":
        protected_source = SESSION / "source-check.tsv"
        inputs = [protected_source, *inputs[1:]]
        with protected_source.open(encoding="utf-8", newline="") as stream:
            originals = {row["group"]: row["source"] for row in csv.DictReader(stream, delimiter="\t")}
        rows = [row for row in read_rows(protected_source)
                if row["sourcelanguage"] == originals[row["group"]]]
    training = None
    if args.stage == "catalog":
        synthetic = TASK / "datasets/syntheticdata"
        files = [synthetic / name for name in ("technical-v1.tsv", "technical-expansion-v1.tsv", "hour-catalog-v1.tsv")]
        inputs.extend(files)
        training_rows = [row for path in files for row in read_rows(path)]
        if {row["group"] for row in training_rows} & {row["group"] for row in read_rows(panel)}:
            raise ValueError("Training and brevity evaluation groups overlap")
        model, training = train(base, tokenizer, training_rows, perf_counter() + args.training_seconds,
                                2, SESSION / "lora-catalog", initial="expanded")
        arms = {"catalog": evaluate(model, tokenizer, rows)}
        model.load_adapter(verified_checkpoint("expanded"), adapter_name="expanded")
        model.set_adapter("expanded")
        arms["expanded"] = evaluate(model, tokenizer, rows)
    elif args.stage in {"terminology", "fidelity"}:
        files = [TASK / "datasets/syntheticdata" / name for name in
                 ("technical-v1.tsv", "technical-expansion-v1.tsv", "hour-terminology-v1.tsv")]
        files.append(SESSION / "source-train.tsv")
        if args.stage == "fidelity":
            files.append(TASK / "datasets/syntheticdata/hour-fidelity-v1.tsv")
        inputs.extend(files)
        training_rows = [row for path in files for row in read_rows(path)]
        if {r["group"] for r in training_rows} & {r["group"] for r in read_rows(PANEL)}:
            raise ValueError("Training groups overlap evaluation")
        initial = trained_checkpoint("terminology") if args.stage == "fidelity" else "expanded"
        model, training = train(base, tokenizer, training_rows, perf_counter() + args.training_seconds,
                                2, SESSION / f"lora-{args.stage}", initial=initial)
        arms = {args.stage: evaluate(model, tokenizer, rows)}
        if args.stage == "fidelity":
            arms["fidelity_copy"] = evaluate(model, tokenizer, rows, prompt_builder=copy_prompt)
    elif args.stage in {"copy-prompt", "pivot"}:
        model = PeftModel.from_pretrained(base, trained_checkpoint("terminology")).eval()
        direct = evaluate(model, tokenizer, rows, prompt_builder=copy_prompt)
        arms = {"copy_prompt": direct}
        if args.stage == "pivot":
            arms["english_pivot"] = via_english(model, tokenizer, rows, direct)
    else:
        model = PeftModel.from_pretrained(base, verified_checkpoint("expanded"), adapter_name="expanded").eval()
        arms = {"expanded": evaluate(model, tokenizer, rows)}
        if args.stage == "markers":
            arms["expanded_markers"] = masked_output(model, tokenizer, rows)
        else:
            candidate = "catalog" if args.stage == "catalog-confirm" else args.candidate
            model.load_adapter(trained_checkpoint(candidate), adapter_name=candidate)
            model.set_adapter(candidate)
            arms[candidate] = evaluate(model, tokenizer, rows)
            if args.stage == "confirmation":
                arms[f"{args.candidate}_copy"] = evaluate(model, tokenizer, rows, prompt_builder=copy_prompt)
    stats = {arm: report(values) for arm, values in arms.items()}
    write_json(SESSION / f"{args.stage}-outputs.json", arms)
    write_json(SESSION / f"{args.stage}.json", {
        "stage": args.stage, "model": ref["id"], "training": training, "results": stats,
        "inputs": {path.relative_to(ROOT).as_posix(): digest(path) for path in inputs},
        "seconds": perf_counter() - start, "gpu": torch.cuda.get_device_name(),
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
    })
    for arm, result in stats.items():
        print(arm, {key: value for key, value in result.items() if key != "directions"}, flush=True)


if __name__ == "__main__":
    main()
