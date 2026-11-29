"""Trace confidence errors back to candidate coverage and product versus host evidence."""

import argparse
from collections import Counter
from pathlib import Path
import re
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import metrics, rows
from hill_confidence_output_parity import RecordedChoices, compare
from hill_host_context_menus import HOST_FIELDS as SUPPLIER_HOST_FIELDS
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.Cliscript.classify import ReferenceClassifier, load_reference, terms
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_inline import split_fields
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_pasted_supplier import confidence_evidence
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.sold_subject import COMPATIBILITY_PHRASES
from teacher import FOLDER, update_current

from runtime.ingest import Product
from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS


ADDITIONAL_HOST_FIELDS = {
    "application", "compatibility", "compatible equipment", "fits", "geschikt voor", "toepassing",
    "anwendung", "geeignet für", "verwendung", "compatibilité", "convient pour",
}
HOST_FIELDS = {literal(value) for value in SUPPLIER_HOST_FIELDS | ADDITIONAL_HOST_FIELDS}
FIELD_NAMES = "|".join(re.escape(name) for name in sorted(SUPPLIER_HOST_FIELDS | ADDITIONAL_HOST_FIELDS,
                                                          key=lambda name: (-len(name), name)))
INLINE_HOST_FIELD = re.compile(rf"(?<!\S)(?P<field>{FIELD_NAMES}):\s+", re.I)


def evidence_roles(evidence):
    product, host = [], []
    for segment in evidence.split(" | "):
        heading, separator, value = segment.partition(": ")
        if not separator:
            value, heading = heading, ""
        key = literal(heading).removeprefix("product property ")
        if key in HOST_FIELDS:
            host.append(value)
        elif key in TITLE_FIELDS | DESCRIPTION_FIELDS or not separator:
            marker = COMPATIBILITY_PHRASES.search(value)
            if marker:
                product.append(value[:marker.start()])
                host.append(value[marker.end():])
            else:
                product.append(value)
    return product, host


def has_caption(parts, labels):
    captions = [" ".join(terms(label)) for label in labels]
    return any(caption and f" {caption} " in f" {' '.join(terms(part))} "
               for part in parts for caption in captions)


def disposition(expected, prediction, menu):
    if prediction == expected:
        return "exact" if expected else "appropriate_review"
    if expected and expected not in menu:
        return "exact_not_offered"
    if not prediction:
        return "abstained_with_exact_offered"
    return "wrong_choice_with_exact_offered" if expected else "issued_on_review_control"


def evaluate(classifier, recorder, profile, catalog, document, cohort, offset):
    outcomes = {row["id"]: row for row in rows(document["accepted"])}
    all_rows = []
    for row in rows(document["panel"]):
        recorded = outcomes[row["id"]]
        recorder.recorded = recorded
        article = Product(row.get("source", "<replayed article>"), row.get("location", row["id"]),
                          row.get("product_id", row["id"]), row.get("supplier_id"), row["evidence"],
                          row["language"], row.get("reason"))
        status, probability, _ = compare(classifier, article, recorded, profile, offset + len(all_rows))
        expected, prediction = row["expected"], recorded["prediction"]
        product, host = evidence_roles(confidence_evidence(row["evidence"], terms))
        if " | " not in row["evidence"]:
            _, inline = split_fields(row["evidence"], INLINE_HOST_FIELD)
            host.extend(value for values in inline.values() for value in values)
        labels = catalog.nodes[prediction].values() if prediction else ()
        all_rows.append({
            "id": row["id"], "group": row["group"], "cohort": cohort,
            "family": expected.rpartition("/")[0] if expected else None,
            "format": row["format"], "language": row["fixture_language"], "status": status,
            "expected": expected, "prediction": prediction, "confidence": probability,
            "correct": prediction == expected,
            "outcome": disposition(expected, prediction, recorded["menu"]),
            "explicit_host_evidence": bool(host),
            "caption_in_product": has_caption(product, labels),
            "caption_in_host": has_caption(host, labels),
            "product_word_count": len(set(terms(" ".join(product)))),
        })
    return all_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    meta, recipe, catalog, adapter, locale, profile = load_reference("cpu")
    if catalog.version != config["catalog"] or profile is None or profile.identifier != config["profile_id"]:
        raise ValueError("The live classifier differs from the frozen CPU profile")
    classifier = ReferenceClassifier(meta, recipe, catalog, adapter, locale, profile, "cpu")
    recorder = RecordedChoices(classifier.base_reference, recipe)
    classifier.model = recorder
    trace, reports = [], {}
    for cohort, receipt in config["cohorts"].items():
        cohort_rows = evaluate(classifier, recorder, profile, catalog, read_json(ROOT / receipt), cohort, len(trace))
        trace.extend(cohort_rows)
        issued = [row for row in cohort_rows if row["status"] == "classified"]
        wrong = [row for row in issued if not row["correct"]]
        reports[cohort] = {
            "rows": len(cohort_rows), "groups": len({row["group"] for row in cohort_rows}),
            "families": len({row["family"] for row in cohort_rows if row["family"]}),
            "disposition": Counter(row["outcome"] for row in cohort_rows),
            "issued_metrics": metrics(issued, [row["confidence"] for row in issued]),
            "wrong_with_explicit_host": sum(row["explicit_host_evidence"] for row in wrong),
            "wrong_with_only_host_caption": sum(row["caption_in_host"] and not row["caption_in_product"] for row in wrong),
            "wrong_without_product_caption": sum(not row["caption_in_product"] for row in wrong),
            "worst_errors": sorted(wrong, key=lambda row: row["confidence"], reverse=True)[:5],
        }
    output = FOLDER / f"{config['id']}.json"
    report = {
        "catalog": catalog.version, "profile": profile.identifier, "cohorts": reports,
        "groups": len({row["group"] for row in trace}), "rows": len(trace),
        "new_model_forwards": 0, "seconds": monotonic() - started,
        "trace": persist(output.with_suffix(".jsonl.gz"), trace),
    }
    write_json(output, report)
    update_current(phase="Audited error causes on hash-matched CPU choices",
                   hill_metrics={"matched archived decisions": len(trace), "new model forwards": 0},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
