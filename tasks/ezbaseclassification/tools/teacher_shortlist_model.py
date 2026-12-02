"""Score two frozen retrieval menus with the same verified LFM3 base model."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.catalog import Catalog
from runtime.semantic import ABSTAIN, CHOICES, SemanticModel, comparison_messages


def metrics(rows, arm):
    counts = Counter(eligible=0, correct=0, wrong=0, abstained=0, controls=0, reviewed=0,
                     control_issues=0, offered=0)
    for row in rows:
        expected, outcome = row["expected"], row["outcomes"][arm]
        prediction = outcome["path"]
        if expected:
            counts["eligible"] += 1
            counts["offered"] += expected in outcome["menu"]
            counts["correct"] += prediction == expected
            counts["wrong"] += prediction is not None and prediction != expected
            counts["abstained"] += prediction is None
        else:
            counts["controls"] += 1
            counts["reviewed"] += prediction is None
            counts["control_issues"] += prediction is not None
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    source = read_json(ROOT / config["paired_evaluation"])
    catalog = Catalog(ROOT / config["catalog"])
    if catalog.version != source["catalog"]:
        raise ValueError("The model menus require their original catalog")
    instructions = (ROOT / config["instructions"]).read_text(encoding="utf-8")
    reference = config["models"][0]
    load_started = perf_counter()
    model = SemanticModel(ROOT / reference["download_path"], reference, device=config["device"])
    load_seconds = perf_counter() - load_started

    results = []
    forwards = 0
    scoring_started = perf_counter()
    for source_row in source["results"]:
        row = {key: source_row[key] for key in ("id", "panel", "language", "title", "expected")}
        row["outcomes"] = {}
        scores_by_menu = {}
        article = f"{source_row['title']} | {source_row['evidence']}"
        for arm, candidate in source_row["outcomes"].items():
            menu = tuple(candidate["paths"])
            if menu not in scores_by_menu:
                messages = comparison_messages(instructions, article, catalog, menu, row["language"])
                scores_by_menu[menu] = model.choose(messages, len(menu))
                forwards += 1
            scores, seconds = scores_by_menu[menu]
            choice = max(scores, key=scores.get)
            prediction = menu[CHOICES.index(choice)] if choice != ABSTAIN else None
            row["outcomes"][arm] = {"menu": menu, "path": prediction, "choice": choice,
                                    "seconds": seconds, "reused_menu_score": arm != "joint"
                                    and menu == tuple(source_row["outcomes"]["joint"]["paths"])}
        results.append(row)
    scoring_seconds = perf_counter() - scoring_started
    measurements = {}
    for panel in ("overall", *source["panels"]):
        rows = [row for row in results if panel == "overall" or row["panel"] == panel]
        measurements[panel] = {arm: metrics(rows, arm) for arm in ("joint", "title_boost")}
    write_json(ROOT / config["output"], {
        "model": reference["id"], "device": model.device, "catalog": catalog.version,
        "measurements": measurements, "paired_cases": len(results), "model_forwards": forwards,
        "load_seconds": load_seconds, "scoring_seconds": scoring_seconds,
        "paired_cases_per_minute": len(results) * 60 / (load_seconds + scoring_seconds),
        "peak_gpu_bytes": model.torch.cuda.max_memory_allocated() if model.device == "cuda" else None,
        "results": results,
    })


if __name__ == "__main__":
    main()
