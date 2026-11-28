"""Replay explicit source-role reviews on matched, frozen model predictions."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import monotonic

from baseline import summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import paired_measures
from hill_model import assert_inputs
from teacher import FOLDER, update_current


def compare(panel, trace, candidate_menu_field, candidate_evidence_field):
    keys = {row["id"]: row for row in normalized_rows(panel)}
    pairs = []
    grouped = defaultdict(list)
    actions = Counter()
    changed = []
    path = ROOT / trace["path"]
    if digest(path) != trace["sha256"]:
        raise ValueError("The archived model trace differs from the compared outcomes")
    with path.open(encoding="utf-8") as stream:
        for item in map(json.loads, stream):
            reference, model = item["reference"], item["candidate"]
            row = keys.pop(reference["id"], None)
            if (not row or row["group"] != reference["group"] or row["expected"] != reference["expected"]
                    or reference["id"] != model["id"] or row["evidence"] != item["evidence"]
                    or row["menu"] != reference["menu"] or row[candidate_menu_field] != model["menu"]
                    or row[candidate_evidence_field] != item.get("challenger_evidence", item["evidence"])):
                raise ValueError("The original and candidate outcomes do not match the frozen source roles")
            guarded_reference = {**reference, "prediction": None} if row["role_review_veto"] else reference
            revised = {**model, "prediction": None} if row["role_review_veto"] else model
            actions.update({row["explicit_role_reason"]: 1})
            outcomes = (reference, guarded_reference, model, revised)
            pairs.append(outcomes)
            grouped[row["scope_evidence"]].append(outcomes)
            if reference["prediction"] != revised["prediction"]:
                changed.append({"id": row["id"], "expected": row["expected"], "reference": reference["prediction"],
                                "model_only": model["prediction"], "role_review": revised["prediction"],
                                "reason": row["explicit_role_reason"], "evidence": row["evidence"],
                                "fixture_language": row["fixture_language"]})
    if keys or len(pairs) != panel["records"]:
        raise ValueError("Need a complete current comparison")

    def scores(rows):
        return {"baseline": summarize(a for a, _, _, _ in rows),
                "explicit_reviews_only": summarize(b for _, b, _, _ in rows),
                "candidate_model_only": summarize(c for _, _, c, _ in rows),
                "candidate_model_and_reviews": summarize(d for _, _, _, d in rows),
                "paired_explicit_reviews": paired_measures((a, b) for a, b, _, _ in rows),
                "paired": paired_measures((a, d) for a, _, _, d in rows)}

    return {**scores(pairs), "by_source_role": {key: scores(value) for key, value in grouped.items()},
            "supported_roles": actions, "changed": changed, "panel": panel, "trace": trace}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    results = {name: compare(cohort["panel"], cohort["trace"], cohort.get("candidate_menu_field", "candidate_menu"),
                             cohort.get("candidate_evidence_field", "evidence"))
               for name, cohort in config["cohorts"].items()}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"cohorts": results, "new_model_forwards": 0, "seconds": monotonic() - started})
    update_current(phase="Measured explicit source-role reviews against the original model decisions",
                   hill_metrics={f"{name} improved exact choices": result["paired"]["eligible"]["correct_gains"]
                                 for name, result in results.items()},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
