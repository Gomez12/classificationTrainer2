"""Replay explicit incompatible sold-material fields over frozen model decisions."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from time import monotonic

from baseline import summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import paired_measures
from hill_material_context import incompatible_supplied_materials
from hill_model import assert_inputs
from teacher import FOLDER, RELEASE, update_current


def measures(pairs):
    return {"baseline": summarize(before for before, _ in pairs),
            "challenger": summarize(after for _, after in pairs), "paired": paired_measures(pairs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    cases = {case["id"]: case for case in normalized_rows(config["panel"])}
    trace = ROOT / config["reference_trace"]["path"]
    pairs, changes, conflicts, by_scope = [], [], [], defaultdict(list)
    seen = set()
    with trace.open(encoding="utf-8") as stream:
        for item in map(json.loads, stream):
            original = item["reference"]
            identity = original["id"]
            case = cases[identity]
            if (identity in seen or item["evidence"] != case["evidence"] or
                    any(case[key] != original[key] for key in ("group", "language", "format", "expected", "menu"))):
                raise ValueError("Frozen material records and archived comparator differ")
            seen.add(identity)
            conflict = incompatible_supplied_materials(case["evidence"], case["menu"], catalog, original["language"])
            candidate = {**original, "prediction": None} if conflict else original
            pair = original, candidate
            pairs.append(pair)
            by_scope[case["scope_evidence"]].append(pair)
            if conflict:
                conflicts.append(identity)
            if candidate["prediction"] != original["prediction"]:
                changes.append({"id": identity, "evidence": case["evidence"], "reference": original["prediction"],
                                "expected": original["expected"], "scope": case["scope_evidence"]})
    if seen != cases.keys():
        raise ValueError("The archived model outcomes are incomplete")
    path = FOLDER / f"{config['id']}.json"
    result = {"catalog": catalog.version, "panel": config["panel"], **measures(pairs),
              "by_scope": {key: measures(records) for key, records in by_scope.items()},
              "changes": changes, "classified_conflicts": conflicts, "new_model_forwards": 0,
              "seconds": monotonic() - started}
    write_json(path, result)
    update_current(phase=f"Replayed material evidence conflicts on {len(pairs)} frozen model decisions",
                   scores={"Explicit supplied material conflict": {key: result[key] for key in ("baseline", "challenger")}},
                   hill_metrics={"matched cases": len(pairs), "changed decisions": len(changes)},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
