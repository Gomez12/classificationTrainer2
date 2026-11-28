"""Check CSV symbol replacements against independently matched Dutch manufacturer titles."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_compare_supplier_downloads import captions
from hill_model import assert_inputs
from hill_reviewed_pdf_products import fold
from teacher import FOLDER, update_current


def recovered_symbols(source, reference):
    left, right = fold(source), fold(reference)
    if len(left) != len(right) or "?" not in left:
        return ()
    changed = []
    for position, (raw, known) in enumerate(zip(left, right, strict=True)):
        if raw == known:
            continue
        if raw != "?" or known.isascii():
            return ()
        changed.append({"position": position, "read": raw, "corroborated": known})
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    counts, supported, unresolved = Counter(), [], []
    checked = set()
    for case in normalized_rows(config["matched_records"]):
        if not case["source"].endswith(".csv"):
            continue
        counts["same-ID pairs"] += 1
        checked.add(case["product_id"])
        a, b = (captions(case[field]) for field in ("source_evidence", "reference_evidence"))
        if case["title_agreement"] == "matching named title":
            counts["already matching titles"] += 1
            continue
        repairs = recovered_symbols(a[0], b[0]) if len(a) == len(b) == 1 else ()
        example = {"source": case["source"], "product_id": case["product_id"],
                   "source_title": a, "bme_title": b, "changes": repairs}
        if repairs:
            counts["symbol difference corroborated"] += 1
            supported.append(example)
        else:
            counts["difference unresolved"] += 1
            unresolved.append(example)
    output = FOLDER / f"{config['id']}.json"
    report = {"matched_distinct_ids": len(checked), "counts": counts,
              "unique_corroborated_ids": len({row["product_id"] for row in supported}),
              "corroborated": supported, "unresolved": unresolved, "training_eligible": False,
              "seconds": monotonic() - started}
    write_json(output, report)
    update_current(phase=f"Checked {counts['same-ID pairs']:,} exact Dutch CSV source pairs for lost symbols",
                   hill_metrics=dict(counts), provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)},
                   device="cpu")


if __name__ == "__main__":
    main()
