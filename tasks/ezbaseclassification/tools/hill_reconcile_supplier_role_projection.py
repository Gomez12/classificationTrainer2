"""Resolve separately stated comparison text against frozen model outcomes."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from time import monotonic

from baseline import summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import paired_measures
from hill_explicit_supplier_role_options import CatalogRoles, REVIEW_ACTIONS
from hill_model import assert_inputs
from hill_supplier_role_review_replay import compare
from teacher import FOLDER, RELEASE, update_current


def reconcile(panel, trace, roles):
    comparison = compare(panel, trace, "menu", "challenger_evidence")
    supplied = {row["id"]: row for row in normalized_rows(panel)}
    pairs, changes, counts = [], [], Counter()
    scopes = defaultdict(list)
    with (ROOT / trace["path"]).open(encoding="utf-8") as stream:
        for item in map(json.loads, stream):
            reference, candidate = item["reference"], item["candidate"]
            row = supplied[reference["id"]]
            role = roles.inspect(row["evidence"])
            if role.action != row["explicit_role_reason"]:
                raise ValueError("The frozen role policy differs from the input guard")
            same_path = role.path and role.path == candidate["prediction"]
            projected = row["challenger_evidence"] != row["evidence"]
            if role.action in REVIEW_ACTIONS:
                result = {**reference, "prediction": None}
                action = "explicit source review"
            elif projected and same_path:
                result = candidate
                action = "corroborated model choice"
            else:
                result = reference
                action = "retain original model decision"
            pair = reference, result
            pairs.append(pair)
            scopes[row["scope_evidence"]].append(pair)
            counts[action] += 1
            if reference["prediction"] != result["prediction"]:
                changes.append({"id": row["id"], "group": row["group"], "expected": row["expected"],
                                "original": reference["prediction"], "revised": result["prediction"],
                                "source_role": role.action, "action": action, "evidence": row["evidence"]})

    def score(results):
        return {"baseline": summarize(reference for reference, _ in results),
                "guarded": summarize(candidate for _, candidate in results), "paired": paired_measures(results)}

    return {**comparison, **score(pairs), "guarded_actions": counts, "guarded_changes": changes,
            "guarded_scopes": {key: score(values) for key, values in scopes.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    roles = CatalogRoles(catalog)
    results = {name: reconcile(item["panel"], item["trace"], roles) for name, item in config["cohorts"].items()}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"catalog": catalog.version, "cohorts": results, "new_model_forwards": 0,
                        "seconds": monotonic() - started})
    update_current(phase="Reconciled corroborated sold-item choices and explicit reviews",
                   hill_metrics={key: result["guarded"]["correct"] for key, result in results.items()},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
