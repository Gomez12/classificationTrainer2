"""Seal all matched learned-review outputs on the prior nine-source cohort."""

import argparse
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path

from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, read_json, write_json
from long_trial import TASK, page
from position_balanced_benchmark_trial import EVIDENCE, OUTCOME, archive_rows, fingerprint, paired_outcome, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=float)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    session = read_json(folder / "progress.json")
    controls = spec["learned_review_aggregate"]
    old_path = (TASK / controls["baseline"]["path"]).resolve()
    if (not old_path.is_relative_to(TASK / "experiments/evaluations")
            or digest(old_path) != controls["baseline"]["sha256"]):
        raise ValueError("The benchmark comparison changed")
    known = read_json(old_path)
    old_pairs = {}
    for descriptor in known["source_traces"].values():
        for row in archive_rows(descriptor, folder):
            if row["method"] != "challenger":
                continue
            key = row["suite"], row["id"]
            previous = old_pairs.setdefault(key, row)
            if fingerprint(previous, EVIDENCE + OUTCOME) != fingerprint(row, EVIDENCE + OUTCOME):
                raise ValueError("A repeated historical comparator output has changed")
    measured = {}
    sources = {}
    for index in controls["source_rounds"]:
        current = session["rounds"][index - 1]
        if (current["status"] not in {"measured", "partial"} or not current.get("teacher_review")
                or current["candidate"] != controls["candidate"] or current["device"] != known["device"]):
            raise ValueError("Use the exact audited output scope and release")
        sources[index] = current["diagnostics"]
        for row in archive_rows(current["diagnostics"], folder):
            key = row["suite"], row["id"]
            if key not in old_pairs or fingerprint(row, EVIDENCE) != fingerprint(old_pairs[key], EVIDENCE):
                raise ValueError("The compared original product or reference label changed")
            if row["reference"] != {f: old_pairs[key][f] for f in (*OUTCOME, "latency_seconds")}:
                raise ValueError("The earlier candidate decisions did not reproduce their recipe")
            previous = measured.setdefault(key, row)
            if fingerprint(previous["learned"], OUTCOME) != fingerprint(row["learned"], OUTCOME):
                raise ValueError("Repeated adapted outcomes are inconsistent")
    if old_pairs.keys() != measured.keys() or len(measured) != known["totals"]["challenger"]["records"]:
        raise ValueError("Complete matched comparison of the original benchmark is required")
    methods = ("reference", "challenger")
    outputs = defaultdict(list)
    panels = defaultdict(lambda: defaultdict(list))
    transitions = Counter()
    changes = Counter()
    for (panel, _), row in measured.items():
        evidence = {field: row[field] for field in EVIDENCE}
        ref, current = ({**row[arm], **evidence} for arm in ("reference", "learned"))
        for method, decided in zip(methods, (ref, current), strict=True):
            outputs[method].append(decided)
            panels[panel][method].append(decided)
        transitions[" -> ".join((paired_outcome(ref), paired_outcome(current)))] += 1
        if row["expected"]:
            before = ref["prediction"] == row["expected"]
            after = current["prediction"] == row["expected"]
            changes["gained"] += after and not before
            changes["lost"] += before and not after
    totals = {method: scores(outputs[method]) for method in methods}
    historical = known["totals"]["challenger"]
    if any(value != historical[key] for key, value in totals["reference"].items()
           if key != "total_latency_seconds") or not isclose(
               totals["reference"]["total_latency_seconds"], historical["total_latency_seconds"]):
        raise ValueError("The combined baseline no longer reproduces earlier summary metrics")
    known_panels = known["panels"]
    figure = {panel: {"label": known_panels[panel]["label"], "dataset_sha256": known_panels[panel]["dataset_sha256"],
                      **{method: scores(results[method]) for method in methods}}
              for panel, results in panels.items()}
    source = known["reference"]["release_id"]
    prior = known["challenger"]["release_id"]
    candidate = controls["candidate"]["release_id"]
    before, after = (totals[arm] for arm in methods)
    receipts = {"reference": known["challenger"], "challenger": controls["candidate"],
                "title": "Matched learner comparison on all nine DirtyInput exports",
                "session": spec["session"], "round": number, "device": known["device"],
                "totals": totals, "panels": figure, "sources": len(figure),
                "evaluation_groups": before["groups"], "eligible_evaluation_groups": before["eligible_groups"],
                "group_weighted_exact": {method: totals[method]["group_weighted_exact"] for method in methods},
                "native_latency": {method: totals[method]["median_latency_seconds"] for method in methods},
                "native_latency_measurement": "Runs occurred at different times on the same GPU.",
                "exact_changes": changes, "article_outcome_transitions": transitions,
                "benchmark_base": controls["baseline"], "source_traces": sources,
                "previous_scope_continuity": {"eligible": before["eligible"], "records": before["records"],
                    "releases": {source: known["totals"]["reference"]["correct"],
                                 prior: before["correct"], candidate: after["correct"]}},
                "scope": "Versioned supplier-source records with provisional Teacher outcomes.",
                "gates": {"no_lost_exact": changes["lost"] == 0,
                          "no_new_wrong_in_total": after["wrong"] <= before["wrong"],
                          "all_explicit_reviews_retained": after["appropriate_reviews"] >= before["appropriate_reviews"],
                          "no_model_errors": after["technical_errors"] == 0},
                "release_eligible": False}
    destination = TASK / "experiments/evaluations" / f"{spec['session']}-learned-review-nine-source-{number:02}.json"
    write_json(destination, receipts)
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "measured", "metrics": {},
              "device": "cpu", "updated_at": now(), "release_eligible": False,
              "phase": "Verified and published the same 264 article-level comparisons across nine sources",
              "totals": totals, "gates": receipts["gates"], "exact_changes": changes,
              "receipt": {"path": destination.relative_to(TASK).as_posix(), "sha256": digest(destination)}}
    write_json(folder / f"result-{number:02}.json", result)
    page(TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html", session, result)


if __name__ == "__main__":
    main()
