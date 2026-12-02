"""Measure a permitted LFM3 product-name query view under the 200-candidate policy."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.retrieval import ProductSearch
from teacher_wide_numeric import Catalog, SemanticModel, WIDTH


WORDS = re.compile(r"[^\W_]+")
INVALID = frozenset("\n<>|{}:")


def query_for(model, instruction, evidence):
    payload = json.dumps({"article": evidence}, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
    encoded = model.encode([{"role": "system", "content": instruction}, {"role": "user", "content": payload}])
    tokenizer = model.tokenizer
    with model.torch.inference_mode():
        result = model.model.generate(**encoded, max_new_tokens=24, do_sample=False, use_cache=True,
                                      pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None
                                      else tokenizer.eos_token_id)
    text = tokenizer.decode(result[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True)
    phrase = text.strip().strip('"').strip()
    if phrase.upper() == "X" or not 1 <= len(WORDS.findall(phrase)) <= 12 or len(phrase) > 110:
        return None
    if INVALID.intersection(phrase):
        return None
    return phrase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    if config["width"] != WIDTH:
        raise ValueError("The query view must preserve 200 candidates")
    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    search = ProductSearch(catalog)
    instruction = (ROOT / config["query_instruction"]).read_text(encoding="utf-8")
    model_ref = config["models"][0]
    model = SemanticModel(ROOT / model_ref["download_path"], model_ref, device="cuda")
    model.model.eval()
    output = ROOT / config["output"]
    reports = {}
    count = 0
    for panel, source in config["panels"].items():
        records = read_json(ROOT / source)
        result, changes = [], []
        metrics = Counter()
        for row in records:
            baseline = row["paths"]
            phrase = query_for(model, instruction, row["evidence"][:1100])
            alt = [path for path, _ in search.retrieve(phrase, 100, "nl-NL")] if phrase else []
            values = [path for path in alt if path not in baseline]
            new = list(dict.fromkeys(baseline[:config["protected_prefix"]] + values + baseline))[:WIDTH]
            if len(new) != WIDTH:
                raise ValueError("Generated search query changed the menu width")
            result.append({**row, "paths": new})
            metrics["cases"] += 1
            metrics["valid_queries"] += phrase is not None
            if expected := row["expected"]:
                before, after = expected in baseline, expected in new
                metrics.update(eligible=1, baseline=before, query_view=after,
                               gains=after and not before, losses=before and not after)
                if before != after:
                    changes.append({"id": row["id"], "expected": expected, "recovered": after})
        path = output.with_name(output.stem + "-" + panel.replace(" ", "-") + "-menus.json")
        write_json(path, result)
        reports[panel] = {"metrics": metrics, "changes": changes,
                          "menus": {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}}
        count += len(records)
        seconds = perf_counter() - started
        write_json(output, {"width": WIDTH, "model": model_ref["id"], "panels": reports, "paired_cases": count,
                            "seconds": seconds, "paired_cases_per_minute": count * 60 / seconds})
        print(f"Measured {panel} at width {WIDTH}", flush=True)


if __name__ == "__main__":
    main()
