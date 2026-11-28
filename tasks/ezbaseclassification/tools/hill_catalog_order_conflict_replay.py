"""Replay an exact ordered-variant conflict guard on frozen model outcomes."""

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
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import CaptionAgreement
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_order_conflict import incompatible_ordered_variants
from teacher import FOLDER, RELEASE, update_current


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    started = monotonic()
    cli.add_argument("--config", type=Path, required=True)
    cfg = read_json(cli.parse_args().config)
    assert_inputs(cfg)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS

    catalog = Catalog(ROOT / cfg["current_catalog"])
    agreement = CaptionAgreement(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    cases = {row["id"]: row for row in normalized_rows(cfg["panel"])}
    trace = ROOT / cfg["reference_trace"]["path"]
    if digest(trace) != cfg["reference_trace"]["sha256"]:
        raise ValueError("The archived comparator changed")
    pairs, changes, by_scope = [], [], defaultdict(list)
    seen = set()
    with trace.open(encoding="utf-8") as stream:
        for item in map(json.loads, stream):
            original = item[cfg["reference_arm"]]
            identity = original["id"]
            source = cases[identity]
            if identity in seen or any(source[field] != original[field] for field in ("group", "expected", "language", "format")):
                raise ValueError("The archived comparator differs from its frozen evidence")
            seen.add(identity)
            evidence = source.get("original_evidence", source["evidence"])
            if (original["menu"] != source[cfg.get("reference_menu_field", "menu")]
                    or item["evidence"] != source["evidence"]):
                raise ValueError("The decision used different product text or offered choices")
            conflict = incompatible_ordered_variants(evidence, agreement)
            candidate = {**original, "prediction": None} if conflict else original
            pairs.append((original, candidate))
            by_scope[source["scope_evidence"]].append((original, candidate))
            if candidate["prediction"] != original["prediction"]:
                changes.append({"id": identity, "expected": source["expected"], "reference": original["prediction"],
                                "evidence": evidence, "scope": source["scope_evidence"]})
    if seen != cases.keys():
        raise ValueError("The frozen comparison needs outcomes for every reviewed fixture")

    def measures(records):
        return {"baseline": summarize(a for a, _ in records), "challenger": summarize(b for _, b in records),
                "effects": paired_measures(records)}

    path = FOLDER / f"{cfg['id']}.json"
    result = {"catalog": catalog.version, **measures(pairs), "by_scope": {key: measures(value) for key, value in by_scope.items()},
              "changes": changes, "groups": len({row["group"] for row in cases.values()}), "seconds": monotonic() - started}
    write_json(path, result)
    update_current(phase=f"Replayed explicit order conflicts on {len(pairs)} matched cases",
                   scores={"Ordered-variant conflict guard": {key: result[key] for key in ("baseline", "challenger")}},
                   hill_metrics={"matched cases": len(pairs), "changed decisions": len(changes)},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
