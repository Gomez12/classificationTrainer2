"""Verify paired adapter outcomes across distinct, independently reviewed native articles."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

from baseline import summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_evaluate import paired_measures
from hill_model import assert_inputs
from teacher import FOLDER, update_current


def verified_study(reference, checkpoint):
    configuration = read_json(ROOT / reference["config"]["path"])
    receipt = read_json(ROOT / reference["receipt"]["path"])
    if (configuration["challenger_adapter"] != checkpoint or configuration["panel"] != receipt["panel"] or
            configuration["use_candidate_evidence"] or configuration["use_candidate_menu"] or
            configuration["department_options"] or configuration.get("reference_department_options")):
        raise ValueError("The model comparison did not retain the same product evidence and choice presentation")
    trace = {key: value for key, value in receipt["trace"].items() if key != "arm"}
    cases = {case["id"]: case for case in normalized_rows(receipt["panel"])}
    results = []
    seen = set()
    for item in source_rows(trace):
        before, after = item["reference"], item["candidate"]
        identity = before["id"]
        case = cases[identity]
        if (identity in seen or item["evidence"] != case["evidence"] or item["choice_locale"] != before["choice_locale"] or
                before["menu"] != case["menu"] or after["menu"] != case["menu"] or
                any(before[key] != case[key] or after[key] != case[key] for key in
                    ("id", "group", "expected", "language", "format"))):
            raise ValueError("A paired model outcome does not match its independently reviewed product")
        seen.add(identity)
        results.append((case, before, after))
    if seen != cases.keys() or len(results) != receipt["planned"]:
        raise ValueError("The paired native model comparison is incomplete")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    checkpoint = read_json(ROOT / config["adaptation"]["path"])["checkpoint"]
    identities, changes, all_pairs = set(), [], []
    by_study = {}
    for scope, descriptor in config["studies"].items():
        pairs = []
        for case, before, after in verified_study(descriptor, checkpoint):
            supplier = case.get("supplier_group", case.get("source", scope))
            identity = supplier, case["product_id"]
            if not identity[1] or identity in identities:
                raise ValueError("A supplier article repeats or lacks an original identifier")
            identities.add(identity)
            if before["prediction"] != after["prediction"]:
                changes.append({"scope": scope, "source_id": case["product_id"], "expected": case["expected"],
                                "original": before["prediction"], "adaptation": after["prediction"],
                                "evidence": case["evidence"]})
            pairs.append((before, after))
        by_study[scope] = {"baseline": summarize(left for left, _ in pairs),
                           "adaptation": summarize(right for _, right in pairs), "paired": paired_measures(pairs)}
        all_pairs.extend(pairs)
    by_change = Counter(change["scope"] for change in changes)
    report = FOLDER / f"{config['id']}.json"
    write_json(report, {"native_product_ids": len(identities), "by_study": by_study,
                        "baseline": summarize(left for left, _ in all_pairs),
                        "adaptation": summarize(right for _, right in all_pairs),
                        "paired": paired_measures(all_pairs), "changes": changes,
                        "new_model_forwards": 0, "seconds": monotonic() - started})
    update_current(phase="Verified the separate native model transfer comparisons and source identity isolation",
                   hill_metrics=dict(by_change), device="cpu",
                   provenance={"path": report.relative_to(ROOT).as_posix(), "sha256": digest(report)})


if __name__ == "__main__":
    main()
