"""Combine reviewed native panels that compare the same sealed releases."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from framework.datasets.registry import read_jsonl
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json


TASK = Path(__file__).resolve().parents[1]
ARMS = ("reference", "challenger")


def count_row(total, row):
    total["records"] += 1
    if row["expected"]:
        total["eligible"] += 1
        total["eligible_classified"] += row["status"] == "classified"
        total["correct"] += row["prediction"] == row["expected"]
    elif row.get("validation_status") == "unresolved":
        total["unresolved"] += 1
    else:
        total["review_controls"] += 1
        total["appropriate_reviews"] += row["status"] == "needs_review"


def report(session, rounds, previous=None):
    archive = read_json(TASK / "experiments/evaluations" / f"{session}.json")
    runs = {item["round"]: item for item in archive["rounds"]}
    packages = None
    panel_results, fingerprints, source_set, seen = {}, {}, set(), set()
    eligible_groups = {side: defaultdict(list) for side in ARMS}
    all_groups = set()
    totals = {side: Counter() for side in ARMS}
    for number in rounds:
        run = runs[number]
        if run["status"] != "measured" or not run.get("teacher_review"):
            raise ValueError("The report requires completed, reviewed measurements")
        pair = run["standalone_bundle"], run["challenger_bundle"]
        if packages is None:
            packages = pair
        elif packages != pair:
            raise ValueError("The runs compare different sealed releases")
        config = read_json(TASK / "experiments/configs" / f"{session}-{number:02}.json")
        descriptor = run["diagnostics"]
        trace = (ROOT / descriptor["path"]).resolve()
        if not trace.is_relative_to(ROOT / ".artifacts") or digest(trace) != descriptor["sha256"]:
            raise ValueError("An original paired trace differs from its fingerprint")
        fingerprints[str(number)] = descriptor
        native = {name: panel for name, panel in config["panels"].items() if panel.get("native_review")}
        rows = defaultdict(lambda: defaultdict(dict))
        for entry in read_jsonl(trace):
            panel = entry["suite"]
            if panel in native:
                versions = rows[panel][entry["id"]]
                if entry["method"] in versions:
                    raise ValueError("The same article and arm were scored more than once")
                versions[entry["method"]] = entry
        for name, panel in native.items():
            if name in panel_results or len(rows[name]) != panel["count"]:
                raise ValueError("A native panel is repeated or incomplete")
            reference = panel["native_review"]
            manifest = TASK / "experiments/candidates/native" / reference["file"]
            if digest(manifest) != reference["sha256"]:
                raise ValueError("A native reference manifest changed before reporting")
            original = read_json(manifest)
            source = original["source_sha256"]
            source_set.add(source)
            counts = {side: Counter() for side in ARMS}
            for locator, versions in rows[name].items():
                entry = original["records"][locator]
                key = (source, locator)
                if key in seen or set(versions) != set(ARMS):
                    raise ValueError("A source article is repeated or missing a paired arm")
                seen.add(key)
                first, second = (versions[side] for side in ARMS)
                matched = first["expected"], first["group"], first.get("validation_status")
                if (matched != (second["expected"], second["group"], second.get("validation_status"))
                        or matched[0] != entry.get("expected")):
                    raise ValueError("The paired article references differ")
                all_groups.add(first["group"])
                for side, row in versions.items():
                    count_row(counts[side], row)
                    if row["expected"]:
                        eligible_groups[side][row["group"]].append(row["prediction"] == row["expected"])
            for side in ARMS:
                totals[side].update(counts[side])
            panel_results[name] = {**counts, "source_runs": [number], "native_review_sha256": reference["sha256"],
                                   "source_sha256": source, "label": panel["label"]}
    if packages is None or not all_groups or not all(eligible_groups.values()):
        raise ValueError("No matched and labeled native article groups were available")
    return {
        "session": session, "method": "Fresh paired classification across reviewed DirtyInput samples",
        "evidence": "Provisional Teacher reference labels",
        "reference": packages[0], "challenger": packages[1], "diagnostics_by_run": fingerprints,
        "sources": len(source_set), "panels": panel_results, "totals": totals,
        "evaluation_groups": len(all_groups), "eligible_evaluation_groups": len(eligible_groups["reference"]),
        "group_weighted_exact": {side: fmean(fmean(group) for group in groups.values())
                                 for side, groups in eligible_groups.items()},
        "previous_comparison": previous,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=identifier)
    parser.add_argument("round", type=int, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--previous")
    parser.add_argument("--title", help="Display title in the task's native evaluation overview")
    args = parser.parse_args()
    result = report(args.session, args.round, args.previous)
    if args.title:
        result["title"] = args.title
    write_json(args.output, result)


if __name__ == "__main__":
    main()
