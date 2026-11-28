"""Measure cross-format DATANORM short-text reconstruction for the same article IDs."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_compare_supplier_downloads import captions
from hill_model import assert_inputs
from hill_reviewed_pdf_products import fold
from teacher import FOLDER, update_current


GERMAN_EXPORT = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue"})


def transliterated(text):
    return fold(text).translate(GERMAN_EXPORT)


def short_fields(evidence):
    return tuple(chunk.removeprefix("Description: ") for chunk in evidence.split(" | ")
                 if chunk.startswith("Description: "))


def compare(record):
    left, right = captions(record["source_evidence"]), captions(record["reference_evidence"])
    second = short_fields(record["source_evidence"])
    if len(left) != 1 or len(right) != 1 or len(second) > 1:
        return "unresolved text field shape", None
    target, title = right[0], left[0]
    merged = " ".join(left + second)
    if fold(target) == fold(title):
        return "named title already matches", title
    if second and fold(target) == fold(merged):
        return "joined texts match", merged
    if transliterated(target) == transliterated(title):
        return "title matches with German export spelling", title
    if second and transliterated(target) == transliterated(merged):
        return "joined texts match with German export spelling", merged
    return "unresolved text difference", None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    measurements = defaultdict(Counter)
    series = defaultdict(dict)
    examples = defaultdict(list)
    for row in normalized_rows(config["matched_records"]):
        source = row["source"]
        if source not in config["datanorm_editions"]:
            continue
        if row["product_id"] in series[source]:
            raise ValueError("Repeated DATANORM article in the exact source join")
        status, projected = compare(row)
        measurements[source][status] += 1
        series[source][row["product_id"]] = row["source_evidence"]
        if len(examples[status]) < 3:
            examples[status].append({**row, "reconstructed_short_text": projected})
    a, b = (series[edition] for edition in config["datanorm_editions"])
    if a.keys() != b.keys() or len(a) != config["expected_count"]:
        raise ValueError("The two DATANORM text editions do not match the frozen exact ID inventory")
    differences = [identity for identity in a if a[identity] != b[identity]]
    output = FOLDER / f"{config['id']}.json"
    result = {"paired_article_ids": len(a), "edition_evidence_differences": len(differences),
              "edition_difference_examples": [{"product_id": identity, "standard": a[identity],
                                                "title_and_type_edition": b[identity]} for identity in differences[:6]],
              "measurements": measurements, "examples": examples, "training_eligible": False,
              "seconds": monotonic() - started}
    write_json(output, result)
    update_current(phase=f"Compared short text fields against the BMEcat titles of {len(a):,} identical article IDs",
                   hill_metrics={"paired article IDs": len(a), "DATANORM text editions differ": len(differences)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
