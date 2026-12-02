"""Compare checkpoints with the fixed two-order 200-path decision policy."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_five_scope import decision
from teacher_wide_calibration import assess
from teacher_wide_numeric import Catalog, evaluate
from teacher_wide_order_stability import pair, rotate


def compare(rows, baseline, challenger):
    groups = defaultdict(Counter)
    changes = []
    for source, original, adapted in zip(rows, baseline, challenger, strict=True):
        expected = source["expected"]
        before, after = decision(original), decision(adapted)
        if expected:
            family = expected.rsplit("/", 1)[0]
            groups[family].update(eligible=1, baseline=before == expected, challenger=after == expected)
        if before != after:
            changes.append({"id": source["id"], "expected": expected, "baseline": before, "challenger": after,
                            "language": source["language"], "format": source.get("format", source.get("source_shape"))})
    paired = Counter()
    for change in changes:
        expected = change["expected"]
        if expected:
            paired.update(gains=change["challenger"] == expected, losses=change["baseline"] == expected)
    return {
        "baseline": assess(baseline, "combined", (0., 0.5, 1.5)),
        "challenger": assess(challenger, "combined", (0., 0.5, 1.5)),
        "group_weighted_exact": {key: sum(counts[key] / counts["eligible"] for counts in groups.values()) / len(groups)
                                 for key in ("baseline", "challenger")},
        "families": len(groups), "paired_changes": paired, "examples": changes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Input changed: {name}")
    started = perf_counter()
    directory = ROOT / config["directory"]
    panels, cohorts = {}, {}
    for name, filename in config["cohorts"].items():
        rows = read_json(ROOT / filename)
        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError(f"Repeated evaluation ID in {name}")
        cohorts[name] = rows
        panels[name] = filename
        rotated = directory / f"{name}-alternate.json"
        write_json(rotated, rotate(rows, config["rotation_seed"]))
        panels[f"{name}-alternate"] = rotated.relative_to(ROOT).as_posix()
    scores_path = directory / "scores.json"
    evaluate({**config, "panels": panels, "output": scores_path.relative_to(ROOT).as_posix()},
             Catalog(ROOT / config["catalog"]))
    scores = read_json(scores_path)
    results = {}
    for name, source in cohorts.items():
        original, alternate = (scores["panels"][label]["cases"] for label in (name, f"{name}-alternate"))
        aligned = {arm: pair(original, alternate, arm, 0.5) for arm in scores["adapters"]}
        results[name] = {arm: compare(source, aligned["reference"], values)
                         for arm, values in aligned.items() if arm != "reference"}
    seconds = perf_counter() - started
    count = sum(len(rows) for rows in cohorts.values())
    write_json(directory / "results.json", {
        "paired_cases": count, "paired_cases_per_minute": 60 * count / seconds, "seconds": seconds,
        "adapters": scores["adapters"], "scores_sha256": digest(scores_path), "panels": results,
        "peak_gpu_bytes": scores["peak_gpu_bytes"],
    })


if __name__ == "__main__":
    main()
