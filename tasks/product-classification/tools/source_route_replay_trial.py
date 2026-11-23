"""Measure when independent article-role decisions can improve the sealed reference."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import monotonic

from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from long_trial import TASK, page
from source_failure_partition_trial import family


def issue_support(primary, alternative):
    leaf = alternative["prediction"]
    semantic = primary["model_seconds"] is not None and alternative["model_seconds"] is not None
    if not leaf or primary["status"] != "needs_review" or not semantic:
        return set()
    support = {"any_review_retry"}
    if leaf in alternative["candidates"][:3]:
        headline = primary["candidates"][:3]
        if leaf in headline:
            support.add("shared_exact_head")
        if any(family(other) == family(leaf) for other in headline):
            support.add("shared_family_head")
    return support


def count_outcome(counts, row):
    expected, leaf = row["expected"], row["prediction"]
    counts["cases"] += 1
    if expected:
        counts["eligible"] += 1
        counts["correct"] += leaf == expected
        counts["wrong"] += bool(leaf and leaf != expected)
        counts["exact_offered"] += expected in row["candidates"]
    elif row["validation_status"] == "unresolved":
        counts["unresolved"] += 1
        counts["unresolved_issued"] += bool(leaf)
    else:
        counts["control"] += 1
        counts["control_review"] += row["status"] == "needs_review"
    counts["technical_errors"] += row["status"] in {"error", "invalid_input"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    session = read_json(folder / "progress.json")
    counts = defaultdict(lambda: defaultdict(Counter))
    stages = defaultdict(lambda: defaultdict(Counter))
    families, groups = defaultdict(set), defaultdict(set)
    originals = {}
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for descriptor in spec["route_replay"]:
            source_number = descriptor["round"]
            prior = session["rounds"][source_number - 1]
            trace = (ROOT / prior["diagnostics"]["path"]).resolve()
            path = TASK / "experiments/configs" / f"{identifier(spec['session'])}-{source_number:02}.json"
            saved = read_json(path)
            if (source_number >= number or prior["status"] != "measured" or not prior.get("teacher_review")
                    or digest(path) != descriptor["config_sha256"]
                    or prior["standalone_bundle"]["manifest_sha256"] != spec["reference"]["manifest_sha256"]
                    or not trace.is_relative_to(folder.resolve()) or digest(trace) != prior["diagnostics"]["sha256"]
                    or saved["arm_policies"] != {"reference": {"retrieval_mode": "baseline"},
                                                  "challenger": {"retrieval_mode": "source_role_top_eight"}}):
                raise ValueError("The original and alternative policies must match the reviewed evaluation")
            pairs = defaultdict(dict)
            for row in read_jsonl(trace):
                key = row["suite"], row["id"]
                if row["method"] in pairs[key]:
                    raise ValueError("A paired decision was unexpectedly repeated")
                pairs[key][row["method"]] = row
            if len(pairs) != sum(item["count"] for item in saved["panels"].values()):
                raise ValueError("Retrospective measurements require complete paired decisions")
            originals[source_number] = prior["diagnostics"]
            for (suite, article), pair in pairs.items():
                if monotonic() >= args.deadline - 10:
                    raise TimeoutError("Paired route replay did not complete within its interval")
                reference, alternative = pair["reference"], pair["challenger"]
                if any(reference[key] != alternative[key] for key in ("expected", "group", "validation_status")):
                    raise ValueError("Compared decisions differ in source group or label")
                evidence = "native" if "native_review" in saved["panels"][suite] else "synthetic"
                cohort = f"round_{source_number}_{evidence}"
                expected = reference["expected"]
                groups[cohort].add(reference["group"])
                if expected:
                    families[cohort].add(family(expected))
                    for arm, decision in pair.items():
                        outcome = "exact" if decision["prediction"] == expected else (
                            "exact_offered_missed" if expected in decision["candidates"] else (
                                "family_only" if any(family(leaf) == family(expected)
                                                     for leaf in decision["candidates"]) else "family_absent"))
                        stages[cohort][arm][outcome] += 1
                    stages[cohort]["both_policies"]["both_correct"] += (
                        reference["prediction"] == expected == alternative["prediction"])
                    stages[cohort]["both_policies"]["either_correct"] += any(
                        decision["prediction"] == expected for decision in pair.values())
                    stages[cohort]["both_policies"]["exact_offered_either"] += any(
                        expected in decision["candidates"] for decision in pair.values())
                supported = issue_support(reference, alternative)
                for method in ("reference", "challenger", "any_review_retry", "shared_exact_head", "shared_family_head"):
                    row = alternative if method == "challenger" or method in supported else reference
                    count_outcome(counts[cohort][method], row)
                if reference["prediction"] != alternative["prediction"]:
                    output.write(json.dumps({"cohort": cohort, "suite": suite, "id": article, "expected": expected,
                        "reference": reference["prediction"], "challenger": alternative["prediction"],
                        "routes": sorted(supported), "validation_status": reference["validation_status"]}) + "\n")
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "measured", "metrics": {},
              "updated_at": now(), "device": "cpu", "release_eligible": False,
              "phase": "Measured contribution of candidate agreement before choosing a recovery policy",
              "route_replay": {"scores": counts, "stages": stages, "sources": originals,
                               "groups": {name: len(values) for name, values in groups.items()},
                               "families": {name: len(values) for name, values in families.items()}}}
    write_json(folder / f"result-{number:02}.json", result)
    page(TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html", session, result)


if __name__ == "__main__":
    main()
