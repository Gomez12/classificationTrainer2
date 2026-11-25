"""Attribute existing model errors to retrieval, ranking or abstention on frozen inputs."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, prediction
from hill_native_role_inventory import assess
from hill_rank_margin import choose, load_arm
from teacher import FOLDER, update_current


def cause(row):
    expected, issued = row["expected"], row["prediction"]
    if not expected:
        return "correct_review" if not issued else "issued_on_review_case"
    if issued == expected:
        return "exact"
    if expected not in row["menu"]:
        return "expected_outside_shortlist"
    option, winner, _ = prediction(row["scores"], row["menu"], 0)
    if option == expected:
        return "correct_winner_below_margin"
    if winner == "X":
        return "model_preferred_review"
    if option.rpartition("/")[0] == expected.rpartition("/")[0]:
        return "model_preferred_sibling"
    return "model_preferred_other_family"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    started = monotonic()
    assert_inputs(config)
    scopes = {}
    for label, descriptors in config["scopes"].items():
        rows = {row["id"]: row for row in normalized_rows(descriptors["panel"])}
        predictions = [row for descriptor in descriptors["traces"] for row in load_arm(descriptor)]
        if len(predictions) != len(rows) or {row["id"] for row in predictions} != rows.keys():
            raise ValueError("Scope predictions must contain exactly the registered benchmark identities")
        metrics = defaultdict(Counter)
        examples = defaultdict(list)
        for scored in predictions:
            row = rows[scored["id"]]
            if any(scored[key] != row[key] for key in ("group", "language", "expected", "format")):
                raise ValueError("Prediction metadata differs from the benchmark")
            if choose(scored, config["rank_margins"])["prediction"] != scored["prediction"]:
                raise ValueError("The active rank margins do not reproduce the frozen decisions")
            category = cause(scored)
            strata = [
                "all", f"format::{row['format']}", f"language::{row['language']}",
                f"kind::{row['kind']}", f"reference::{row.get('reference_grade', 'catalog-derived')}",
                *(f"signal::{signal}" for signal in sorted(assess(row["evidence"]))),
            ]
            for stratum in strata:
                metrics[stratum].update((category, "records"))
                if row["expected"]:
                    metrics[stratum]["eligible"] += 1
                    metrics[stratum]["wrong"] += bool(scored["prediction"] and scored["prediction"] != row["expected"])
            if category not in {"exact", "correct_review"} and len(examples[category]) < 3:
                examples[category].append({
                    "id": row["id"], "expected": row["expected"], "prediction": scored["prediction"],
                    "answer": scored["answer"], "format": row["format"], "kind": row["kind"],
                })
        scopes[label] = {"metrics": metrics, "examples": examples}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"scopes": scopes, "seconds": monotonic() - started})
    update_current(phase="Attributed the selected model's measured errors across the frozen panels",
                   hill_metrics={f"{scope} groups": data["metrics"]["all"]["records"]
                                 for scope, data in scopes.items()},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)},
                   device="cpu")


if __name__ == "__main__":
    main()
