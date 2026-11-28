"""Compare strict and permissive recovery of catalog cases with independently named hierarchy."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import monotonic

from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import paired_measures
from hill_model import OPTION_SYMBOLS, assert_inputs
from teacher import FOLDER, update_current


def candidate_path(case, model_agreement):
    if case["prediction"] or not case["answer"]:
        return case["prediction"]
    menu = case["menu"]
    supported = case["qualified_hierarchy"]
    if supported not in menu or case["answer"] not in OPTION_SYMBOLS[:len(menu)]:
        return None
    ranked = menu[OPTION_SYMBOLS.index(case["answer"])]
    return supported if not model_agreement or ranked == supported else None


def summarize(rows):
    results = {"records": 0, "eligible": 0, "correct": 0, "wrong": 0, "controls": 0, "reviewed": 0}
    for row in rows:
        expected, prediction = row["expected"], row["prediction"]
        results["records"] += 1
        results["eligible"] += bool(expected)
        results["correct"] += bool(expected and prediction == expected)
        results["wrong"] += bool(expected and prediction and prediction != expected)
        results["controls"] += not expected
        results["reviewed"] += not expected and not prediction
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    cases = list(normalized_rows(config["panel"]))
    if len(cases) != len({case["id"] for case in cases}):
        raise ValueError("Qualified review comparison includes repeated records")
    output = FOLDER / f"{config['id']}.json"
    results = {}
    for mode, model_agreement in (("full hierarchy and model agree", True), ("full hierarchy with a ranked leaf", False)):
        pairs, by_scope, changes = [], defaultdict(list), []
        for case in cases:
            prediction = candidate_path(case, model_agreement)
            later = {**case, "prediction": prediction}
            pair = case, later
            pairs.append(pair)
            by_scope[case["scope"]].append(pair)
            if prediction != case["prediction"]:
                changes.append({"id": case["id"], "expected": case["expected"], "group": case["group"],
                                "prediction": prediction, "gap": case["gap"], "scope": case["scope"],
                                "score_category": case.get("score_category"), "evidence": case["evidence"]})

        def metrics(records):
            return {"baseline": summarize(before for before, _ in records),
                    "challenger": summarize(after for _, after in records), "paired": paired_measures(records)}

        results[mode] = {**metrics(pairs), "by_scope": {key: metrics(records) for key, records in by_scope.items()},
                         "changes": changes}
    report = {"cases": len(cases), "groups": len({case["group"] for case in cases}),
              "results": results, "new_model_forwards": 0, "seconds": monotonic() - started}
    write_json(output, report)
    update_current(phase=f"Compared exact context on {len(cases)} archived model reviews",
                   hill_metrics={mode: len(value["changes"]) for mode, value in results.items()},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
