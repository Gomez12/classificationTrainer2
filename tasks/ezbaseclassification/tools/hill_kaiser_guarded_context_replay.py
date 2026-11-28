"""Replay exact measurements with guards for explicit variants and material evidence."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from time import monotonic

from baseline import summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_compare_supplier_downloads import captions
from hill_evaluate import paired_measures
from hill_model import assert_inputs
from teacher import FOLDER, update_current


def contextual_type_supported(row):
    title, = captions(row["catalog_evidence"])
    if re.search(r"\bperilex\b", title, flags=re.IGNORECASE):
        return False
    return bool(row["type_options"] or
                row["verified_plastic"] and re.match(r"kabelverschraubung\b", title, flags=re.IGNORECASE))


def replay(cohort):
    typed = {row["id"]: row for row in normalized_rows(cohort["typed_source"])}
    pairs, examples = [], []
    counts = Counter()
    for line in (ROOT / cohort["evaluated"]["path"]).read_text().splitlines():
        item = json.loads(line)
        old, measured = item["reference"], item["candidate"]
        row = typed[old["id"]]
        if (row["catalog_evidence"] != item["evidence"] or old["id"] != measured["id"] or
                any(old[field] != measured[field] for field in ("expected", "group", "format", "language"))):
            raise ValueError("The replay source does not belong to the measured product")
        apply = contextual_type_supported(row)
        guarded = measured if apply else old
        counts["records"] += 1
        counts["scoped product evidence"] += apply
        counts["changed outcomes from unguarded recipe"] += guarded["prediction"] != measured["prediction"]
        if guarded["prediction"] != measured["prediction"]:
            examples.append({"product_id": row["product_id"], "before": old["prediction"],
                             "unrestricted": measured["prediction"], "guarded": guarded["prediction"],
                             "expected": old["expected"]})
        pairs.append((old, measured, guarded))
    if counts["records"] != cohort["records"] or len({old["id"] for old, _, _ in pairs}) != len(pairs):
        raise ValueError("The replay configuration does not match the measured identities")
    return {"counts": counts, "baseline": summarize(a for a, _, _ in pairs),
            "original_context": summarize(b for _, b, _ in pairs),
            "guarded_context": summarize(c for _, _, c in pairs),
            "guarded_effects": paired_measures((a, c) for a, _, c in pairs), "changed_examples": examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    results = {name: replay(cohort) for name, cohort in config["cohorts"].items()}
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"panels": results, "seconds": monotonic() - started,
                      "scope": "Post-review policy replay using unchanged, fingerprinted model measurements."})
    update_current(phase="Replayed measured German product context with explicit scope guards",
                   hill_metrics={name: panel["counts"]["changed outcomes from unguarded recipe"]
                                 for name, panel in results.items()},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
