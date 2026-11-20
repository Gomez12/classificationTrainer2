"""Measure current native error coverage and the trade-offs of review-only cutoffs."""

import argparse
from collections import Counter, defaultdict
import json
from math import isfinite
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic

from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, read_json, write_json
from long_trial import TASK, page


def summarize(rows, minimum_margin=None):
    counts = Counter()
    for row in rows:
        kind = row["validation_status"]
        if kind == "unresolved":
            counts["unresolved"] += 1
            continue
        issue = row["status"] == "classified"
        margin = row["margin"]
        supported_score = isinstance(margin, (int, float)) and isfinite(margin)
        if issue and minimum_margin is not None and supported_score and margin < minimum_margin:
            issue = False
            counts["changed_to_review"] += 1
        if kind == "insufficient":
            counts["review_controls"] += 1
            counts["appropriate_reviews"] += not issue
            continue
        if kind != "provisional_exact" or not row["expected"]:
            raise ValueError("Unexpected native reference status")
        expected = row["expected"]
        counts["eligible"] += 1
        counts["issued"] += issue
        counts["exact"] += issue and row["prediction"] == expected
        if issue and row["prediction"] == expected:
            continue
        candidates = row["candidates"]
        if expected in candidates:
            counts["miss_with_exact_candidate"] += 1
            counts["miss_with_exact_candidate_first"] += candidates[0] == expected
        else:
            counts["miss_without_exact_candidate"] += 1
        counts["wrong_issues"] += issue
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    progress = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    target = folder / f"result-{number:02}.json"
    started = now()
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running",
              "started_at": started, "updated_at": started,
              "device": "cpu", "phase": "Verifying measured native classification traces", "metrics": {}}
    write_json(target, result)
    page(report, progress, result)
    artifact = spec["comparison"]
    path = (TASK / artifact["path"]).resolve()
    if not path.is_relative_to(TASK.resolve()) or digest(path) != artifact["sha256"]:
        raise ValueError("The verified native comparison changed")
    verified = read_json(path)
    if verified["challenger"]["manifest_sha256"] != spec["reference"]["manifest_sha256"]:
        raise ValueError("The selected native candidate differs from the diagnostic sample")
    rows = defaultdict(dict)
    for run, source in verified["diagnostics_by_run"].items():
        trace = (ROOT / source["path"]).resolve()
        if not trace.is_relative_to(ROOT / ".artifacts") or digest(trace) != source["sha256"]:
            raise ValueError("The source diagnostic trace changed")
        allowed = {name for name, entry in verified["panels"].items() if int(run) in entry["source_runs"]}
        with trace.open(encoding="utf-8") as stream:
            for line in stream:
                if monotonic() > args.deadline - 15:
                    raise TimeoutError("Native trace audit exceeded its bounded interval")
                entry = json.loads(line)
                if entry["suite"] in allowed and entry["method"] == "challenger":
                    group = rows[entry["suite"]]
                    if entry["recorded_reference"] or entry["id"] in group:
                        raise ValueError("Expected a fresh uniquely indexed native outcome")
                    group[entry["id"]] = entry
    if any(len(rows[name]) != entry["challenger"]["records"] for name, entry in verified["panels"].items()):
        raise ValueError("The native diagnostic sample is incomplete")
    all_cases = [entry for group in rows.values() for entry in group.values()]
    baseline = summarize(all_cases)
    expected = verified["totals"]["challenger"]
    for key, original in (("eligible", "eligible"), ("exact", "correct"), ("issued", "eligible_classified"),
                          ("unresolved", "unresolved"), ("appropriate_reviews", "appropriate_reviews")):
        if baseline[key] != expected[original]:
            raise ValueError("The measured native baseline was not reproduced")
    cutoffs = spec["cutoffs"]
    if not cutoffs or cutoffs != sorted(set(cutoffs)) or any(not 0 < x < 20 for x in cutoffs):
        raise ValueError("Provide predeclared, distinct diagnostic margins")
    result["native_risk_review"] = {
        "baseline": baseline, "records": len(all_cases),
        "by_panel": {name: summarize(group.values()) for name, group in rows.items()},
        "cutoffs": {str(cutoff): summarize(all_cases, cutoff) for cutoff in cutoffs},
    }
    memory = getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    result.update(status="measured", finished_at=now(), updated_at=now(),
                  phase="Saved native candidate coverage and review trade-offs", peak_process_rss_bytes=memory)
    write_json(target, result)
    page(report, progress, result)


if __name__ == "__main__":
    main()
