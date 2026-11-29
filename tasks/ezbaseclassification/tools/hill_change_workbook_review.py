"""Verify an explicit review on compact model codes through the CPU classifier."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_confidence_preview_smoke import verify
from hill_datanorm_score_compare import choice_status
from hill_model import assert_inputs, bounded_stop
from hill_supplier_change_workbook import change_rows
from tasks.ezbaseclassification.deliverables.Cliscript.classify import (
    ReferenceClassifier, iter_file_products, load_reference,
)
from tasks.ezbaseclassification.deliverables.agenttrained.runtime import downloaded_supplier
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.change_workbook import (
    compact_model_identifier, model_code_only,
)
from teacher import FOLDER, PROGRESS, update_current


def compare_reader(path, stop):
    original = list(iter_file_products(path, ".xlsx"))
    expected = {f"{sheet}:{ordinal}" for sheet, ordinal, row in change_rows(path)
                if compact_model_identifier(row.get("typ"))}
    normalize = downloaded_supplier.normalized

    def with_review_scope(row, *args, **kwargs):
        product = normalize(row, *args, **kwargs)
        return replace(product, evidence="") if model_code_only(row) else product

    with patch.object(downloaded_supplier, "normalized", with_review_scope):
        candidate = list(iter_file_products(path, ".xlsx"))
    removed = {}
    for before, after in zip(original, candidate, strict=True):
        if monotonic() >= stop:
            raise TimeoutError("The complete change-workbook comparison exceeded its bound")
        if before.location in expected:
            if not before.evidence or after != replace(before, evidence=""):
                raise ValueError("A compact model-code row lost more than its classification evidence")
            removed[before.location] = after
        elif before != after:
            raise ValueError("The scoped rule changed a descriptive or noncompact workbook row")
    if set(removed) != expected:
        raise ValueError("The scoped reader and independent workbook census disagree")
    return original, removed


def compare_decisions(config, candidates, classifier):
    summaries, examples = {}, []
    for name, location in config["scores"].items():
        score_receipt = read_json(ROOT / location)
        articles = {row["id"]: row for row in rows(score_receipt["panel"]) if row["format"] == "change-workbook"}
        scores = {row["id"]: row for row in rows(score_receipt["accepted"])}
        counts = Counter()
        for identity, source in articles.items():
            outcome = scores[identity]
            prior = choice_status(source, outcome["prediction"])
            candidate = candidates.get(source["location"])
            counts.update({"articles": 1, "scope entered": candidate is not None, f"original {prior}": 1})
            if candidate is None:
                counts[f"candidate {prior}"] += 1
                continue
            if candidate.product_id != source["product_id"] or prior == "exact":
                raise ValueError("The candidate scope removes an exact or mismatched source article")
            result = classifier.classify(candidate)
            if result["ProductId"] != source["product_id"]:
                raise ValueError("The model-code review changed the article identity")
            verify(result, "needs_review", "insufficient_information")
            counts["candidate review"] += 1
            if prior == "known_wrong" and len(examples) < 8:
                examples.append({"id": source["product_id"], "original": outcome["prediction"],
                                 "original_confidence": outcome["confidence"], "candidate": result})
        summaries[name] = counts
    if classifier.model is not None:
        raise ValueError("A compact model-code review loaded the model")
    return summaries, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=20)
    original, candidates = compare_reader(ROOT / config["workbook"], stop)
    reference = load_reference("cpu")
    if reference[-1].identifier != config["profile_id"]:
        raise ValueError("The live score-producing profile differs from the registered reference")
    summaries, examples = compare_decisions(config, candidates, ReferenceClassifier(*reference, "cpu"))
    receipt = FOLDER / f"{config['id']}.json"
    counts = {"rows": len(original), "compact_codes_referred": len(candidates),
              "unchanged_rows": len(original) - len(candidates)}
    write_json(receipt, {"catalog": reference[2].version, "normalization": counts, "matched_outputs": summaries,
                         "examples": examples, "model_forwards": 0, "seconds": monotonic() - started})
    update_current(phase="Audited the compact model-code review on the complete assortment workbook",
                   hill_metrics=counts, device="cpu",
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)})


if __name__ == "__main__":
    main()
