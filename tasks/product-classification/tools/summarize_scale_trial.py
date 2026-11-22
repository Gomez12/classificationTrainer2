"""Publish aggregate comparisons from the reviewed source-scale experiment."""

import argparse
from collections import Counter
from pathlib import Path

from framework.datasets.registry import read_jsonl
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from long_trial import TASK


def counts(rows):
    summary = Counter(eligible=0, exact=0, wrong=0, appropriate_reviews=0, review_controls=0,
                      unresolved=0, unresolved_issued=0, exact_option_present=0, technical_failures=0)
    for row in rows:
        issued = row["status"] == "classified"
        if row["status"] in {"invalid_input", "error"}:
            summary["technical_failures"] += 1
        if row.get("validation_status") == "unresolved":
            summary["unresolved"] += 1
            summary["unresolved_issued"] += issued
        elif expected := row["expected"]:
            summary["eligible"] += 1
            summary["exact"] += row["prediction"] == expected
            summary["wrong"] += issued and row["prediction"] != expected
            summary["exact_option_present"] += expected in row["candidates"]
        else:
            summary["review_controls"] += 1
            summary["appropriate_reviews"] += row["status"] == "needs_review"
    summary["records"] = len(rows)
    return dict(summary)


def compared(folder, archive, round_number, *, native):
    run = next(entry for entry in archive["rounds"] if entry["round"] == round_number)
    if not run.get("teacher_review") or run["status"] not in {"measured", "partial"}:
        raise ValueError("An aggregate comparison requires reviewed paired measurements")
    trace = run["diagnostics"]
    path = (ROOT / trace["path"]).resolve()
    if not path.is_relative_to(folder) or digest(path) != trace["sha256"]:
        raise ValueError("The paired trace fingerprint changed")
    observations = {}
    for case in read_jsonl(path):
        if bool(case.get("validation_status")) != native:
            continue
        key = case["suite"], case["id"]
        arms = observations.setdefault(key, {})
        if case["method"] in arms:
            raise ValueError("A paired observation was logged twice")
        arms[case["method"]] = case
    for arms in observations.values():
        if set(arms) != {"reference", "challenger"}:
            raise ValueError("Unmatched observation")
        a, b = (arms[method] for method in ("reference", "challenger"))
        if any(a.get(field) != b.get(field) for field in ("expected", "group", "validation_status")):
            raise ValueError("The arms disagree on the reference case")
    chosen = set(key[0] for key in observations)
    panels = {name: data for name, data in run["panels"].items() if name in chosen}
    if len(observations) != sum(panel["paired"] for panel in panels.values()):
        raise ValueError("The trace differs from the recorded sample size")
    totals = {arm: counts([options[arm] for options in observations.values()])
              for arm in ("reference", "challenger")}
    return {"round": round_number, "status": run["status"], "runtime_seconds": run["runtime_seconds"],
            "trace": trace, "panels": panels, "totals": totals, "reference": run["reference"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    parser.add_argument("output", type=Path)
    parser.add_argument("--final-comparison", type=int)
    args = parser.parse_args()
    session = identifier(args.session)
    folder = (ROOT / ".artifacts" / session).resolve()
    archive = read_json(folder / "progress.json")
    comparisons = {
        "LoRA · 332 updates": compared(folder, archive, 10, native=True),
        "Ten options": compared(folder, archive, 12, native=True),
        "Ten options · reversed": compared(folder, archive, 13, native=True),
        "Ten options · alternate code": compared(folder, archive, 14, native=True),
        "Eight options · review retry": compared(folder, archive, 16, native=True),
        "Eight options · agreement check": compared(folder, archive, 17, native=True),
    }
    scopes = list(comparisons.values())
    first = scopes[0]
    if any(item["totals"]["reference"] != first["totals"]["reference"]
           or item["reference"] != first["reference"] or set(item["panels"]) != set(first["panels"])
           or item["status"] != "measured" for item in scopes):
        raise ValueError("The selected arms are not aligned to one complete source cohort")
    totals = {"reference": first["totals"]["reference"],
              **{name: result["totals"]["challenger"] for name, result in comparisons.items()}}
    receipt = {
        "id": f"{session}-native-development",
        "scope": "Source-stratified blind draw from the sealed DirtyInput holdout pools.",
        "status": "complete_development_comparison",
        "reference": first["reference"],
        "totals": totals,
        "panels": first["panels"],
        "comparisons": comparisons,
        "decision": "Keep the recommended experimental package. More exact labels on this cohort came with higher error counts.",
    }
    if args.final_comparison:
        receipt["independent_confirmation"] = {name: compared(folder, archive, args.final_comparison, native=native)
                                               for name, native in (("synthetic", False), ("native", True))}
    write_json(args.output, receipt)


if __name__ == "__main__":
    main()
