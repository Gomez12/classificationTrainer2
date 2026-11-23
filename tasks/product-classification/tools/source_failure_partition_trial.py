"""Attribute archived source outcomes to family recall, leaf recall and selection."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from long_trial import TASK, page


def family(path):
    return path.rsplit("/", 1)[0]


def checked_traces(source):
    sid = identifier(source["session"])
    archive_path = TASK / "experiments/evaluations" / f"{sid}.json"
    if digest(archive_path) != source["archive_sha256"]:
        raise ValueError("The archived Teacher review changed")
    archive = read_json(archive_path)
    run = next(row for row in archive["rounds"] if row["round"] == source["round"])
    trace = run["diagnostics"]
    path = ROOT / trace["path"]
    if (run["status"] != "measured" or not run.get("teacher_review") or not run.get("device")
            or digest(path) != trace["sha256"]):
        raise ValueError("The prior run must have reviewed, unchanged predictions")
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def classify_failure(state, row):
    state["records"] += 1
    state["issues"] += row["status"] == "classified"
    state["technical_errors"] += row["status"] in {"invalid_input", "error"}
    expected = row["expected"]
    ranked = row["candidates"]
    issued = row["prediction"]
    if row["validation_status"] == "unresolved":
        state["unresolved"] += 1
        state["unresolved_issued"] += issued is not None
        return "unresolved"
    if expected is None:
        key = "control_review" if row["status"] == "needs_review" else "control_other"
        state[key] += 1
        return key
    state["eligible"] += 1
    state["wrong"] += bool(issued and issued != expected)
    state["expected_leaf_offered"] += expected in ranked
    state["expected_family_offered"] += any(family(path) == family(expected) for path in ranked)
    state["same_family_wrong"] += bool(issued and issued != expected and family(issued) == family(expected))
    if issued == expected:
        key = "correct"
    elif row["model_seconds"] is None:
        key = "before_model"
    elif expected in ranked:
        key = "offered_wrong" if issued else "offered_review"
    elif any(family(path) == family(expected) for path in ranked):
        key = "family_only"
    else:
        key = "family_missing"
    state[key] += 1
    return key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    groups, families, records = set(), set(), set()
    by_cohort = defaultdict(lambda: defaultdict(Counter))
    by_language = defaultdict(lambda: defaultdict(Counter))
    overall = defaultdict(Counter)
    cohorts = {}
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for source in spec["previous_development"]:
            cohort = source["session"]
            methods = defaultdict(dict)
            for row in checked_traces(source):
                arm = row["method"]
                key = (row["suite"], row["id"])
                if key in methods[arm]:
                    raise ValueError("Duplicate outcome in a matched trace")
                methods[arm][key] = row
            reference, challenger = methods["reference"], methods["challenger"]
            if set(challenger) != set(reference) or len(reference) != source["articles"]:
                raise ValueError("The previous comparison is incomplete")
            if (groups.intersection(row["group"] for row in reference.values())
                    or records.intersection(row["id"] for row in reference.values())):
                raise ValueError("The archived cohorts overlap")
            groups.update(row["group"] for row in reference.values())
            records.update(row["id"] for row in reference.values())
            families.update(family(row["expected"]) for row in reference.values() if row["expected"])
            for key, original in reference.items():
                challenger_row = challenger[key]
                fields = ("expected", "group", "validation_status", "language")
                if any(original[field] != challenger_row[field] for field in fields):
                    raise ValueError("Compared arms use a different reference or normalized product")
                states = {}
                for arm, row in (("reference", original), ("challenger", challenger_row)):
                    states[arm] = classify_failure(overall[arm], row)
                    classify_failure(by_cohort[cohort][arm], row)
                    classify_failure(by_language[arm][row["language"]], row)
                identity_hash = sha256(original["id"].encode()).hexdigest()
                output.write(json.dumps({"article_sha256": identity_hash, "group": original["group"],
                    "language": original["language"], "expected": original["expected"], "dispositions": states,
                    "reference_first": original["candidates"][:3], "reference_issued": original["prediction"],
                    "challenger_issued": challenger_row["prediction"]}) + "\n")
            cohorts[cohort] = len(reference)
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "measured",
              "metrics": {}, "updated_at": now(), "device": "cpu", "release_eligible": False,
              "phase": "Saved paired archived failure sources",
              "outcome_partition": {"cohorts": cohorts, "groups": len(groups), "families": len(families),
                                    "articles": len(records), "totals": overall,
                                    "by_cohort": by_cohort, "by_language": by_language}}
    write_json(folder / f"result-{number:02}.json", result)
    page(report, read_json(folder / "progress.json"), result)


if __name__ == "__main__":
    main()
