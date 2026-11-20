"""Compare score thresholds at matched support sensitivity using frozen measurements."""

import argparse
from collections import defaultdict
from math import ceil
from pathlib import Path
from time import monotonic

from binary_support_trial import summarize
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, read_json, write_json
from long_trial import TASK, page


ARMS = ("reference", "challenger")


def threshold(cases, minimum_sensitivity):
    support = sorted((score for options in cases for expected, score in options if expected), reverse=True)
    if not support or not 0 < minimum_sensitivity <= 1:
        raise ValueError("Calibration needs labels for supported candidates and a valid sensitivity")
    return support[ceil(len(support) * minimum_sensitivity) - 1]


def roc_ordering(cases):
    correct, incorrect = [], []
    for options in cases:
        for expected, score in options:
            (correct if expected else incorrect).append(score)
    if not correct or not incorrect:
        return None
    credit = sum(float(a > b) + 0.5 * (a == b) for a in correct for b in incorrect)
    return credit / (len(correct) * len(incorrect))


def measured_panels(trace, source):
    pairs = defaultdict(dict)
    for line in trace:
        key = line["panel"], line["case"]
        if line["arm"] not in ARMS or line["arm"] in pairs[key]:
            raise ValueError("Ambiguous recorded arm")
        pairs[key][line["arm"]] = line
    panels = defaultdict(lambda: defaultdict(list))
    for (panel, _), pair in pairs.items():
        first, second = (pair[arm] for arm in ARMS)
        for name in ("candidate_paths", "group", "contrast"):
            if first[name] != second[name]:
                raise ValueError("The two measurements used different candidates")
        if [choice[0] for choice in first["supported_and_score"]] != [choice[0] for choice in second["supported_and_score"]]:
            raise ValueError("The two measurements used different labels")
        for arm, row in pair.items():
            panels[panel][arm].append(row["supported_and_score"])
    for panel, result in source["support_panels"].items():
        if any(len(panels[panel][arm]) != result["observed_articles"] for arm in ARMS):
            raise ValueError("A recorded panel is incomplete")
    return panels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=float)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    session = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    number = spec["round"]
    settings = spec["calibration"]
    source = next(row for row in session["rounds"] if row["round"] == settings["source_round"])
    if source["status"] != "measured" or not source.get("teacher_review") or not source.get("support_scores"):
        raise ValueError("Calibration requires a completed and reviewed candidate-score experiment")
    descriptor = source["diagnostics"]
    path = (ROOT / descriptor["path"]).resolve()
    if (not path.is_relative_to(folder.resolve()) or digest(path) != descriptor["sha256"]
            or descriptor["sha256"] != settings["diagnostics_sha256"]):
        raise ValueError("Recorded support scores differ from the pinned trace")
    started = now()
    panels = measured_panels(read_jsonl(path), source)
    control = settings["development_panel"]
    thresholds = {arm: threshold(panels[control][arm], settings["minimum_sensitivity"]) for arm in ARMS}
    reports, rankings = {}, {}
    for panel, sides in panels.items():
        if monotonic() >= args.deadline - 15:
            raise TimeoutError("The complete recorded support comparison did not fit the review interval")
        reports[panel], rankings[panel] = {}, {}
        for arm, cases in sides.items():
            cut = thresholds[arm]
            reports[panel][arm] = summarize([[(expected, value - cut) for expected, value in row] for row in cases])
            rankings[panel][arm] = roc_ordering(cases)
    result = {
        "round": number, "hypothesis": spec["hypothesis"], "status": "measured", "device": "cpu",
        "started_at": started, "updated_at": now(), "finished_at": now(), "metrics": {},
        "phase": "Saved threshold estimates learned from the development panel",
        "comparison_mode": "fixed-sensitivity score replay", "support_panels": source["support_panels"],
        "support_scores": reports, "support_calibration": {**settings, "thresholds": thresholds, "area_under_roc": rankings},
        "standalone_bundle": source["standalone_bundle"], "learned_adapter": source["learned_adapter"],
    }
    write_json(folder / f"result-{number:02}.json", result)
    page(report, session, result)


if __name__ == "__main__":
    main()
