"""Prepare a bounded slice of historical labeled inputs for the current CLI."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

from baseline import summarize
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_confidence_fit import rows
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from tasks.ezbaseclassification.deliverables.Cliscript.classify import ReferenceClassifier, load_reference
from teacher import FOLDER, update_current

from runtime.catalog import terms
from runtime.retrieval import evidence_terms
from runtime.role_retrieval import product_fields


def prepare_inputs(cases, classifier, traces):
    preceding = {}
    for descriptor in traces:
        filename = descriptor["path"]
        needed = {row["id"] for row in cases if row["historical_trace"] == filename}
        if needed:
            preceding[filename] = {row["id"]: row for row in source_rows(descriptor) if row["id"] in needed}
    stats = Counter()
    frozen, old = [], []
    for row in cases:
        stats["records"] += 1
        menu = []
        if not row.get("reason") and terms(row["evidence"]):
            views = menu_views(classifier.weighted, row, terms, evidence_terms)
            menu = candidate_menus(row, views, classifier.lexical, classifier.roles, product_fields)["fused_eight"]
        historical = preceding[row["historical_trace"]][row["id"]]
        if row["expected"] != historical["expected"]:
            raise ValueError("Historical results do not use the linked reference")
        if menu == historical["menu"]:
            stats["same_ordered_menu"] += 1
            if historical.get("reference_key"):
                stats["same_menu_with_archived_prompt_fingerprint"] += 1
        else:
            stats["changed_ordered_menu"] += 1
        if row["expected"]:
            stats["exact_references"] += 1
            stats["exact_in_current_menu"] += row["expected"] in menu
        frozen.append({**row, "menu": menu})
        old.append(historical)
    return frozen, old, dict(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    started = monotonic()
    assert_inputs(config)
    meta, recipe, catalog, adapter, typed_locale, profile = load_reference("cpu")
    if (catalog.version != config["catalog"] or profile is None
            or profile.identifier != config["confidence_profile"]):
        raise ValueError("The selected CLI preview or catalog changed before replay preparation")
    classifier = ReferenceClassifier(meta, recipe, catalog, adapter, typed_locale, profile, "cpu")
    corpus = rows(config["corpus"])
    if ids := config.get("case_ids"):
        indexed = {row["id"]: row for row in corpus}
        cases = [indexed[key] for key in ids]
    else:
        start, stop = config["range"]
        if not 0 <= start < stop <= len(corpus):
            raise ValueError("The requested replay slice is outside the frozen corpus")
        cases = corpus[start:stop]
    if len({row["id"] for row in cases}) != len(cases):
        raise ValueError("A replay slice must contain unique cases")
    traces = read_json(ROOT / config["coverage_configuration"]["path"])["model_traces"]
    frozen, old, counts = prepare_inputs(cases, classifier, traces)
    output = FOLDER / f"{config['id']}.json"
    report = {
        "catalog": catalog.version, "confidence_profile": profile.identifier, "counts": counts,
        "panel": persist(output.with_suffix(".jsonl.gz"), frozen),
        "historical_predictions": persist(output.with_name(output.stem + "-historical.jsonl.gz"), old),
        "historical_metrics": summarize(old), "new_model_forwards": 0, "seconds": monotonic() - started,
    }
    write_json(output, report)
    update_current(phase=f"Prepared {len(frozen)} archived cases for current CLI replay",
                   hill_metrics=counts, provenance={"path": output.relative_to(ROOT).as_posix(),
                                                    "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
