"""Report exact and raw sibling discrimination on a frozen same-menu panel."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_five_scope import decision
from teacher_wide_calibration import assess
from teacher_wide_order_stability import pair


def review(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["expected"].rsplit("/", 1)[0]].append(row)
    pair_metrics = Counter(families=0, both_exact=0, raw_sibling_separation=0,
                           same_path_issued=0, both_review=0)
    observations = []
    for family, examples in groups.items():
        first, second = examples
        if first["paths"] != second["paths"] or first["expected"] == second["expected"]:
            raise ValueError("Expected two different leaves on an identical catalog menu")
        outcomes = [decision(item) for item in examples]
        choices = first["paths"]
        true_paths = [item["expected"] for item in examples]
        indices = [choices.index(path) + 1 for path in true_paths]
        gaps = []
        for index, row in enumerate(examples):
            values = row["scores"]["combined"]
            gaps.append(values[indices[index]] - values[indices[1 - index]])
        pair_metrics.update(families=1, both_exact=outcomes == true_paths,
                            raw_sibling_separation=min(gaps) > 0,
                            same_path_issued=outcomes[0] is not None and outcomes[0] == outcomes[1],
                            both_review=outcomes[0] is None and outcomes[1] is None)
        observations.append({"family": family, "rows": [item["id"] for item in examples],
                             "expected": true_paths, "issued": outcomes, "relative_margins": gaps})
    return {"cases": assess(rows, "combined", (0., 0.5, 1.5)),
            "pairs": pair_metrics, "observations": observations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Input changed: {name}")
    raw = read_json(ROOT / config["scores"])
    if raw["width"] != 200 or raw["adapters"] != config["adapters"]:
        raise ValueError("Score book failed its published model and menu checks")
    measures = {}
    for key in config["panels"]:
        first, second = (raw["panels"][name]["cases"] for name in (key, f"{key}-alternate"))
        measures[key] = {arm: review(pair(first, second, arm, 0.5)) for arm in raw["adapters"]}
    write_json(ROOT / config["output"], {"panels": measures, "width": 200,
               "scope": "Both true siblings are offered in all development and confirmation menus."})


if __name__ == "__main__":
    main()
