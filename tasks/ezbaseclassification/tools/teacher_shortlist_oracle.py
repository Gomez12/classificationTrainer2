"""Measure whether the model selects a verified path once it is offered."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_shortlist_prompt import ABSTAIN, CHOICES, Catalog, SemanticModel, json_prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    retrieval = read_json(ROOT / config["paired_evaluation"])
    baseline = read_json(ROOT / config["baseline_model_evaluation"])
    reference = config["models"][0]
    catalog = Catalog(ROOT / config["catalog"])
    if baseline["catalog"] != catalog.version or baseline["model"] != reference["id"]:
        raise ValueError("Archived choices require their original catalog and model")
    instructions = (ROOT / config["instructions"]).read_text(encoding="utf-8")

    began = perf_counter()
    model = SemanticModel(ROOT / reference["download_path"], reference, device=config["device"])
    load_seconds = perf_counter() - began
    started = perf_counter()
    results = []
    counts = Counter()
    for row, prior in zip(retrieval["results"], baseline["results"], strict=True):
        if row["id"] != prior["id"] or row["expected"] != prior["expected"]:
            raise ValueError("Cached and new cases must have matching expected outcomes")
        expected = row["expected"]
        if not expected:
            continue
        original = prior["outcomes"]["json_joint"]
        if original["menu"] != row["outcomes"]["joint"]["paths"]:
            raise ValueError("Cached model choices require the original candidate menu")
        if expected in original["menu"]:
            counts.update(offered=1, offered_correct=original["path"] == expected)
            continue

        evidence = f"{row['title']} | {row['evidence']}"
        remaining = original["menu"][:7]
        outcomes = {}
        for position, menu in (("first", [expected, *remaining]), ("last", [*remaining, expected])):
            prompt = json_prompt(instructions, evidence, catalog, menu, row["language"])
            scores, duration = model.choose(prompt, len(menu))
            choice = max(scores, key=scores.get)
            path = menu[CHOICES.index(choice)] if choice != ABSTAIN else None
            outcomes[position] = {"menu": menu, "path": path, "seconds": duration, "scores": scores}
            counts.update({f"{position}_correct": path == expected,
                           f"{position}_wrong": path is not None and path != expected,
                           f"{position}_review": path is None})
        counts.update(omitted=1, position_changes_outcome=outcomes["first"]["path"] != outcomes["last"]["path"])
        results.append({key: row[key] for key in ("id", "panel", "language", "title", "expected")}
                       | {"original_path": original["path"], "diagnostic_outcomes": outcomes})
    scoring_seconds = perf_counter() - started
    write_json(ROOT / config["output"], {"catalog": catalog.version, "model": reference["id"],
                                         "scope": "Diagnostic using ground truth as an inserted option",
                                         "counts": counts, "results": results, "paired_cases": len(results),
                                         "model_forwards": 2 * len(results),
                                         "archived_predictions_reused": counts["offered"],
                                         "load_seconds": load_seconds, "scoring_seconds": scoring_seconds,
                                         "paired_cases_per_minute": len(results) * 60 / (load_seconds + scoring_seconds)})


if __name__ == "__main__":
    main()
