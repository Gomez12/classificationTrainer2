"""Attribute matched native errors to exact-leaf and catalog-family availability."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic

from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, read_json, write_json
from long_trial import TASK, page


def common_depth(expected, predicted):
    depth = 0
    for left, right in zip(expected.split("/"), predicted.split("/") if predicted else []):
        if left != right:
            break
        depth += 1
    return depth


def measure(row):
    expected, prediction = row["expected"], row["prediction"]
    shortlist = row["candidates"]
    detail = Counter({"articles": 1})
    if row["validation_status"] == "unresolved":
        detail["unresolved"] += 1
    elif not expected:
        detail["review_controls"] += 1
        detail["appropriate_reviews"] += row["status"] == "needs_review"
    else:
        detail["eligible"] += 1
        detail["exact"] += prediction == expected
        detail["wrong"] += row["status"] == "classified" and prediction != expected
        rank = shortlist.index(expected) + 1 if expected in shortlist else None
        depth = max((common_depth(expected, leaf) for leaf in shortlist), default=0)
        for level in range(1, 5):
            detail[f"shortlist_level{level}"] += depth >= level
            detail[f"issued_level{level}"] += common_depth(expected, prediction) >= level
        if prediction != expected:
            key = {4: "miss_exact_offered", 3: "miss_only_family_offered", 2: "miss_only_level2_offered",
                   1: "miss_only_branch_offered", 0: "miss_no_branch_offered"}
            detail[key[depth]] += 1
            if rank:
                detail["miss_exact_top2"] += rank <= 2
                detail["miss_exact_lower"] += rank > 2
                detail["wrong_with_exact"] += row["status"] == "classified"
        detail["semantic_calls"] += row["model_seconds"] is not None
    return detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    archive = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    runs = {row["round"]: row for row in archive["rounds"]}
    total = Counter()
    breakdown = defaultdict(Counter)
    result = {"round": spec["round"], "hypothesis": spec["hypothesis"], "status": "running",
              "started_at": now(), "device": "cpu", "metrics": {},
              "hierarchy_attribution": total, "by_panel": breakdown,
              "method": "Exact replay of previously measured predictions and offered catalog paths"}

    def publish(phase):
        result.update(phase=phase, updated_at=now(),
                      peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{spec['round']:02}.json", result)
        page(report, archive, result)

    publish("Verifying the prior native outputs and unchanged compatibility scope")
    carry = runs[spec["continuity_audit_round"]]
    if (carry["status"] != "measured" or not carry.get("teacher_review") or carry["guard_scope"]["guard_applies"]
            or carry["challenger_bundle"]["manifest_sha256"] != spec["reference"]["manifest_sha256"]):
        raise ValueError("The archived reference outputs cannot be carried forward")
    prior = carry["standalone_bundle"]["manifest_sha256"]
    supported = {prior, spec["reference"]["manifest_sha256"]}
    seen = set()
    with (folder / f"diagnostics-{spec['round']:02}.jsonl").open("x", encoding="utf-8") as output:
        for descriptor in spec["hierarchy_sources"]:
            run = runs[descriptor["round"]]
            trace = (ROOT / run["diagnostics"]["path"]).resolve()
            if (run["status"] != "measured" or not run.get("teacher_review")
                    or run["challenger_bundle"]["manifest_sha256"] not in supported
                    or not trace.is_relative_to(ROOT / ".artifacts")
                    or digest(trace) != run["diagnostics"]["sha256"]
                    or descriptor["sha256"] != run["diagnostics"]["sha256"]):
                raise ValueError("The matched inference trace or bundle fingerprint changed")
            panels = descriptor["panels"]
            counts = Counter()
            for row in read_jsonl(trace):
                if row["suite"] not in panels or row["method"] != "challenger":
                    continue
                if monotonic() >= args.deadline - 10:
                    raise TimeoutError("The hierarchy diagnostic exceeded its bounded run")
                identity = row["suite"], row["id"]
                if identity in seen or row["recorded_reference"]:
                    raise ValueError("The audit requires unique fresh original outcomes")
                seen.add(identity)
                counts[row["suite"]] += 1
                detail = measure(row)
                breakdown[row["suite"]].update(detail)
                total.update(detail)
                output.write(json.dumps({"suite":row["suite"],"id":row["id"],
                    "group":row["group"],"expected":row["expected"],"prediction":row["prediction"],
                    "status":row["status"],"candidates":row["candidates"],"hierarchy":dict(detail)}) + "\n")
            if counts != {key:run["panels"][key]["paired"] for key in panels}:
                raise ValueError("The archived panel count changed")
            output.flush()
    if len(seen) != spec["expected_articles"]:
        raise ValueError("The fixed aggregate denominator changed")
    result["status"] = "measured"
    publish("Saved measured candidate and issued hierarchy error counts")


if __name__ == "__main__":
    main()
