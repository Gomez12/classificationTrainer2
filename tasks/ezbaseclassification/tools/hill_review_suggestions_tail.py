"""Replay review-list cutoffs and compare retention on labeled cases."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from teacher import FOLDER, update_current


def keep_candidates(options, policy):
    if not options or policy["kind"] == "all":
        return options
    if policy["kind"] == "abstention":
        floor = max(0, 1 - sum(option["score"] for option in options))
    else:
        floor = options[0]["score"] * policy["fraction"]
    protected = policy["minimum"]
    return [option for index, option in enumerate(options) if index < protected or option["score"] >= floor]


def measure(records, policy):
    result = Counter()
    lost_cases = []
    for row in records:
        original = row["baseline"]
        if not original:
            continue
        retained = keep_candidates(original, policy)
        expected = row["expected"]
        result.update({"reviews": 1, "options": len(retained), "trimmed": len(retained) < len(original)})
        if not expected:
            continue
        before = {option["path"] for option in original}
        after = {option["path"] for option in retained}
        section = expected.rsplit("/", 2)[0] + "/"
        lost = expected in before and expected not in after
        result.update({"eligible": 1, "exact_retained": expected in after, "exact_lost": lost,
                       "different_section": sum(not path.startswith(section) for path in after)})
        if lost:
            lost_cases.append({"id": row["id"], "expected": expected, "baseline": original,
                               "trimmed": retained})
    return {"metrics": result, "lost_examples": lost_cases[:6]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    report = {}
    for label, item in config["cohorts"].items():
        replay = read_json(ROOT / item["receipt"]["path"])
        cases = replay["cohorts"][item["cohort"]]["records"]
        report[label] = {key: measure(cases, rule) for key, rule in config["policies"].items()}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"cohorts": report, "policies": config["policies"], "seconds": monotonic() - started})
    update_current(phase="Replayed review-suggestion ranking rules on saved matched results", device="cpu",
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
