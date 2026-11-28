"""Check whether model choices corroborate newly nominated supplier options."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import monotonic

from baseline import summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import paired_measures
from hill_model import assert_inputs
from teacher import FOLDER, update_current


def decisions(panel, trace):
    scored = ROOT / trace["path"]
    if digest(scored) != trace["sha256"]:
        raise ValueError("The native outcome trace changed after measurement")
    valid = {row["id"]: row for row in normalized_rows(panel)}
    rows, outcomes, changes = [], Counter(), []
    with scored.open(encoding="utf-8") as stream:
        for item in map(json.loads, stream):
            reference, candidate = item["reference"], item["candidate"]
            row = valid.pop(reference["id"], None)
            if (not row or row["evidence"] != item["evidence"] or row["menu"] != reference["menu"]
                    or row["candidate_menu"] != candidate["menu"] or row["expected"] != reference["expected"]):
                raise ValueError("The candidate trace is not matched to the signed source evidence")
            result = candidate
            if reference["menu"] != candidate["menu"]:
                path = row["supplied_type_path"]
                if not path or path in reference["menu"] or path not in candidate["menu"]:
                    raise ValueError("The menu change lacks its exact source-supported option")
                if candidate["prediction"] and candidate["prediction"] != path:
                    result = {**candidate, "prediction": None}
                    outcomes["unrelated issued choices moved to review"] += 1
                    changes.append({"id": row["id"], "expected": row["expected"], "product_id": row["product_id"],
                                    "offered_type": path, "old_prediction": candidate["prediction"]})
                elif candidate["prediction"] == path:
                    outcomes["corroborated new choices"] += 1
            rows.append((reference, candidate, result))
    if valid or len(rows) != panel["records"]:
        raise ValueError("The native menu comparison is incomplete")
    reference = summarize(a for a, _, _ in rows)
    raw = summarize(b for _, b, _ in rows)
    corroborated = summarize(c for _, _, c in rows)
    return {"baseline": reference, "expanded": raw, "corroborated": corroborated,
            "paired": paired_measures((a, c) for a, _, c in rows), "actions": outcomes,
            "changes": changes, "panel": panel, "trace": trace}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    cohorts = {name: decisions(data["panel"], data["trace"]) for name, data in config["cohorts"].items()}
    receipt = FOLDER / f"{config['id']}.json"
    write_json(receipt, {"cohorts": cohorts, "new_model_forwards": 0, "seconds": monotonic() - started})
    update_current(phase="Checked alternate menu choices against exact proposed product types",
                   hill_metrics={name: value["actions"]["unrelated issued choices moved to review"]
                                 for name, value in cohorts.items()},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)}, device="cpu")


if __name__ == "__main__":
    main()
