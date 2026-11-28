"""Attribute native evaluation errors to menu coverage, choices, and unsupported issues."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_model import assert_inputs
from hill_selective_family_retry import write_trace
from teacher import FOLDER, update_current


def cause(expected, chosen, menu):
    if expected:
        if chosen == expected:
            return "exact issued"
        if expected not in menu:
            return "exact path absent, other path issued" if chosen else "exact path absent, review"
        return "exact path offered, other path issued" if chosen else "exact path offered, review"
    return "review control issued a class" if chosen else "review control correctly reviewed"


def cohort(config):
    cases = {row["id"]: row for row in normalized_rows(config["panel"])}
    by_cause, examples = Counter(), defaultdict(list)
    verified = {}
    for item in source_rows(config["trace"]):
        outcome = item["reference"]
        key = outcome["id"]
        case = cases[key]
        menu, chosen = outcome["menu"], outcome["prediction"]
        if (key in verified or item["evidence"] != case["evidence"] or menu != case["menu"] or
                (chosen and chosen not in menu) or any(case[field] != outcome[field] for field in
                                                       ("group", "expected", "language", "format"))):
            raise ValueError("A native score differs from the directly graded original input")
        verified[key] = outcome
        expected = case["expected"]
        reason = cause(expected, chosen, menu)
        by_cause[reason] += 1
        if len(examples[reason]) < 3:
            examples[reason].append({"id": key, "product_id": case.get("product_id"), "expected": expected,
                                     "prediction": chosen, "evidence": case["evidence"],
                                     "source_location": case.get("source_location", case.get("location"))})
    if verified.keys() != cases.keys():
        raise ValueError("The native error audit requires every outcome from the frozen case list")
    report = {"cases": len(cases), "product_groups": len({case["group"] for case in cases.values()}),
              "mechanisms": by_cause, "examples": examples}
    return report, [(case, verified[key]) for key, case in cases.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    cohorts, merged, cached = {}, {}, []
    total = Counter()
    for name, spec in config["cohorts"].items():
        report, verified = cohort(spec)
        cohorts[name] = report
        total.update(report["mechanisms"])
        for case, reference in verified:
            if case["id"] in merged or not reference.get("reference_key"):
                raise ValueError("A source identity or reference prompt fingerprint is unavailable for reuse")
            merged[case["id"]] = {**case, "original_scope_evidence": case.get("scope_evidence"), "scope_evidence": name}
            cached.append({"reference": reference})
    path = FOLDER / f"{config['id']}.json"
    panel = persist(path.with_suffix(".jsonl.gz"), merged.values())
    reference_trace = {**write_trace(f"{config['id']}-reference", cached), "arm": "reference"}
    write_json(path, {"cohorts": cohorts, "measured_case_views": sum(total.values()), "mechanisms": total,
                      "scope": "Reviewed direct input views from selected product-type and review cohorts",
                      "comparison_panel": panel, "reference_trace": reference_trace,
                      "new_model_forwards": 0, "seconds": monotonic() - started})
    update_current(phase="Attributed graded native errors to missing exact options, model choice, and unsupported issues",
                   hill_metrics=dict(total), device="cpu",
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)})


if __name__ == "__main__":
    main()
