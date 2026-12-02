"""Evaluate structured exclusion handling on paired EZ-base score boards."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_wide_calibration import assess
from teacher_wide_numeric import Catalog, evaluate
from teacher_wide_order_stability import pair, rotate
from teacher_wide_role_stress import SEPARATELY


def project(evidence, locale):
    excluded = SEPARATELY.get(locale)
    if excluded is None:
        return evidence
    kept = [part for part in evidence.split(" | ")
            if part.partition(": ")[0].strip().casefold() != excluded.casefold()]
    return " | ".join(kept) if any(part.strip() for part in kept) else evidence


def decision(row, class_margin=0.5, review_margin=1.5):
    scores = row["scores"]["combined"]
    first, second = sorted(range(1, len(scores)), key=scores.__getitem__, reverse=True)[:2]
    if scores[first] - scores[second] >= class_margin and scores[first] - scores[0] >= review_margin:
        return row["paths"][first - 1]
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = read_json(args.config)
    for filename, checksum in config["inputs"].items():
        if digest(ROOT / filename) != checksum:
            raise ValueError(f"Input changed: {filename}")
    started = perf_counter()
    directory = ROOT / config["directory"]
    board = read_json(ROOT / config["source"])
    panels = {}
    if challenger_source := config.get("challenger_source"):
        projected = read_json(ROOT / challenger_source)
        for baseline, challenger in zip(board, projected, strict=True):
            identifiers = ("id", "expected", "language")
            if any(baseline[key] != challenger[key] for key in identifiers):
                raise ValueError("Challenger board must keep the same case identities and labels")
    else:
        projected = [{**row, "evidence": project(row["evidence"], row["language"])} for row in board]
    for arm, rows in [("baseline", board), ("challenger", projected)]:
        for order, arranged in [("original", rows), ("alternate", rotate(rows, config["rotation_seed"]))]:
            path = directory / f"{arm}-{order}.json"
            write_json(path, arranged)
            panels[f"{arm}-{order}"] = path.relative_to(ROOT).as_posix()
    scores_path = directory / "scores.json"
    evaluate({**config, "panels": panels, "output": scores_path.relative_to(ROOT).as_posix()},
             Catalog(ROOT / config["catalog"]))
    scores = read_json(scores_path)
    arms = {}
    for arm in ("baseline", "challenger"):
        arms[arm] = pair(scores["panels"][f"{arm}-original"]["cases"],
                         scores["panels"][f"{arm}-alternate"]["cases"], "reference", 0.5)
    outcomes = []
    groups = defaultdict(list)
    for source, modified, baseline, challenger in zip(
        board, projected, arms["baseline"], arms["challenger"], strict=True
    ):
        family = source.get("family") or (source.get("expected") or source["id"]).rsplit("/", 1)[0]
        outcome = {"id": source["id"], "family": family, "source": source.get("source", ""),
                   "language": source["language"], "expected": source["expected"],
                   "modified": source["evidence"] != modified["evidence"] or source["paths"] != modified["paths"],
                   "baseline": decision(baseline), "challenger": decision(challenger)}
        outcomes.append(outcome)
        if outcome["expected"]:
            groups[family].append(outcome)
    slices = defaultdict(list)
    for index, source in enumerate(board):
        slices[source.get("condition", "exclusion")].append(index)
    elapsed = perf_counter() - started
    write_json(directory / "results.json", {
        "paired_cases": len(board), "seconds": elapsed, "paired_cases_per_minute": len(board) * 60 / elapsed,
        "families": len(groups), "languages": Counter(row["language"] for row in board),
        "changed_inputs": sum(row["modified"] for row in outcomes),
        "metrics": {arm: assess(rows, "combined", (0., 0.5, 1.5)) for arm, rows in arms.items()},
        "conditions": {
            condition: {arm: assess([rows[index] for index in indices], "combined", (0., 0.5, 1.5))
                        for arm, rows in arms.items()}
            for condition, indices in slices.items()
        },
        "group_weighted_exact": {
            arm: sum(sum(row[arm] == row["expected"] for row in group) / len(group)
                     for group in groups.values()) / len(groups) for arm in arms
        },
        "differences": [row for row in outcomes if row["baseline"] != row["challenger"]],
        "scores_sha256": digest(scores_path), "peak_gpu_bytes": scores["peak_gpu_bytes"],
    })


if __name__ == "__main__":
    main()
