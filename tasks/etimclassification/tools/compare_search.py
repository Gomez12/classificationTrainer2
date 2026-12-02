"""Compare original, multi-view and model-normalized candidate retrieval on frozen cases."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from itertools import product

import torch
from pathlib import Path
from time import monotonic

from runtime.decisions import CLASS_LIMIT, ClassSearch, MultiViewClassSearch, class_prompt
from runtime.infer import choose_scores, score_decisions
from runtime.dense import fuse_rankings
from runtime.model import ChoiceModel, verify_model_files
from tools.prepare_cases import ARTIFACTS, read_rows


def original_evidence(row):
    return row["prompt"].splitlines()[1].removeprefix("Product: ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = json.loads(parser.parse_args().config.read_text())
    catalogs = json.loads((ARTIFACTS / "catalogs.json").read_text())
    model_ref = config["models"][0]
    model_path = Path("../..") / model_ref["download_path"]
    verify_model_files(model_path, model_ref["files"])
    loaded = monotonic()
    model = ChoiceModel(model_path, Path("../..") / config["adapter"] if config.get("adapter") else None)
    judge_adapters = {"": "default"}
    if config.get("incumbent_adapter"):
        model.model.load_adapter(Path("../..") / config["incumbent_adapter"], adapter_name="incumbent")
        judge_adapters = {":candidate": "default", ":incumbent": "incumbent"}
    rows = []
    for spec in config["panels"]:
        path = Path(spec["path"])
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
                raise ValueError(f"Panel changed after configuration: {path}")
        if spec["name"].startswith("natural_development"):
            for i, row in enumerate(json.loads(path.read_text())):
                release = row.get("version", "10.0")
                if row["class_id"] not in catalogs[release]["Class"]:
                    raise ValueError(f"Unknown class {row['class_id']}")
                rows.append({**row, "id": str(i), "group_id": str(i), "version": release,
                             "panel": spec["name"]})
        else:
            for row in read_rows(spec["name"] + ".jsonl"):
                if row["kind"] == "class":
                    rows.append({**row, "evidence": original_evidence(row), "panel": spec["name"]})
    release_set = {row["version"] for row in rows}
    catalogs = {key: value for key, value in catalogs.items() if key in release_set}
    cache = config.get("cached_menus")
    if cache:
        path = ARTIFACTS / cache["path"]
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != cache["sha256"]:
                raise ValueError("The cached menu comparison changed")
        prior = json.loads(path.read_text())
        for row, saved in zip(rows, prior["results"], strict=True):
            for key in ("panel", "id", "version", "class_id", "locale", "evidence"):
                if row[key] != saved[key]:
                    raise ValueError("Cached menu belongs to a different product")
            row["terms"] = saved["terms"]
            row["menus"] = saved["menus"]
        translation_seconds = 0
    else:
        original = ClassSearch(catalogs, [])
        multi = MultiViewClassSearch(catalogs)
        started = monotonic()
        business_terms = []
        for index in range(0, len(rows), 16):
            batch = rows[index:index + 16]
            business_terms.extend(model.search_terms([row["evidence"] for row in batch]))
        translation_seconds = monotonic() - started
        for row, terms in zip(rows, business_terms, strict=True):
            row["terms"] = terms
            row["menus"] = {
                "original": original.lookup(row["version"], row["evidence"]),
                "multiview": multi.lookup(row["version"], row["evidence"]),
                "normalized": multi.lookup(row["version"], row["evidence"], terms),
            }
        if config.get("dense_adapter"):
            from tools.fit_retrieval import load_dense_search

            index = load_dense_search(config, catalogs)
            dense = index(rank_inputs=[(row["version"], row["evidence"]) for row in rows])
            for row, candidates in zip(rows, dense, strict=True):
                row["menus"]["dense"] = candidates[:CLASS_LIMIT]
                row["menus"]["dense_fusion"] = fuse_rankings(row["menus"]["normalized"], candidates)
    arms = config.get("arms", list(rows[0]["menus"]))
    if config.get("include_normalized_context"):
        arms.append("normalized_context")
        for row in rows:
            row["menus"]["normalized_context"] = row["menus"]["normalized"]
    settings = list(product(config.get("class_unknown_biases", [0]), config.get("class_rank_priors", [0])))
    started_scoring = monotonic()
    for name in arms:
        inputs = [(class_prompt(catalogs[row["version"]], row["version"],
                                row["evidence"] + (" | English product terms: " + row["terms"]
                                                   if name == "normalized_context" and row["terms"] else ""),
                                row["menus"][name], row["locale"]), len(row["menus"][name])) for row in rows]
        for judge, peft_name in judge_adapters.items():
            if config.get("incumbent_adapter"):
                model.model.set_adapter(peft_name)
            scores = torch.cat(list(score_decisions(model, inputs, batch_size=8)))
            for bias, prior in settings:
                for row, (position, margin) in zip(rows, choose_scores(scores, bias, prior), strict=True):
                    menu = row["menus"][name]
                    row.setdefault("predictions", {})[f"{name}:{bias:g}:{prior:g}{judge}"] = {
                        "class": menu[position] if position < len(menu) else None, "margin": margin,
                    }
    measure = {}
    for panel in {row["panel"] for row in rows}:
        measure[panel] = {}
        panel_rows = [item for item in rows if item["panel"] == panel]
        for name in arms:
            for (bias, prior), judge in product(settings, judge_adapters):
                count, group_hits = Counter(), {}
                key = f"{name}:{bias:g}:{prior:g}{judge}"
                for row in panel_rows:
                    count["cases"] += 1
                    count["offered"] += row["class_id"] in row["menus"][name]
                    count["retrieval_top1"] += row["menus"][name][:1] == [row["class_id"]]
                    actual = row["predictions"][key]["class"]
                    correct = actual == row["class_id"]
                    count["correct"] += correct
                    count["abstained"] += actual is None
                    group_hits.setdefault(row["group_id"], []).append(correct)
                measure[panel][key] = {**count, "groups": len(group_hits),
                                       "group_weighted_accuracy": sum(sum(hits) / len(hits)
                                                                       for hits in group_hits.values()) / len(group_hits)}
    elapsed = monotonic() - loaded
    report = {"measurements": measure, "combinations": len(rows) * len(arms) * len(settings) * len(judge_adapters), "cases": len(rows),
              "elapsed_seconds": elapsed, "translation_seconds": translation_seconds,
              "paired_cases_per_minute": len(rows) * 60 / elapsed,
              "scoring_seconds": monotonic() - started_scoring, "results": rows}
    (ARTIFACTS / (config["id"] + ".json")).write_text(json.dumps(report, ensure_ascii=True, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "results"}, indent=2))



if __name__ == "__main__":
    main()
