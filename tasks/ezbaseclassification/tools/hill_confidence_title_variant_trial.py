"""Test a limited confidence projection for qualified variants of a generic title."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import metrics, rows
from hill_datanorm_score_compare import choice_status
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference, product_fields, terms
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import FIELDS, literal
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_context import (
    SUPPLIED_FIELDS, ConfidenceContext, canonical_fields,
)
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_features import FEATURES, features
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_pasted_supplier import confidence_evidence
from teacher import FOLDER, update_current

from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS


def supported_variant(evidence, context, leaf):
    fields = canonical_fields(evidence).split(" | ")
    if context.agreement.inspect(" | ".join(fields)).reason != "title and ordered variant disagree":
        return False
    titles, orders = set(), set()
    for field in fields:
        name, separator, value = field.partition(": ")
        if separator and name in context.agreement.names:
            titles.add(literal(value))
        if separator and name in context.agreement.order_fields:
            orders.add(literal(value))
    if len(titles) != 1 or len(orders) != 1:
        return False
    name, item = next(iter(titles)), next(iter(orders))
    if not item.startswith(name + ", "):
        return False
    with_exact_title = [f"Name: {item}" if field.partition(": ")[0] in context.agreement.names else field
                        for field in fields]
    return context.agreement.inspect(" | ".join(with_exact_title)).corroborated == leaf


def controls(catalog, context):
    by_family = defaultdict(list)
    for leaf in catalog.leaves:
        by_family[leaf.rpartition("/")[0]].append(leaf)
    count = Counter()
    for locale in catalog.languages:
        assortment, field, _ = FIELDS[locale]
        if literal(field) not in context.agreement.order_fields or not SUPPLIED_FIELDS <= context.agreement.order_fields:
            raise ValueError("The runtime ordered-variant field lookup changed")
        for leaves in by_family.values():
            if count[locale] >= 5:
                break
            if len(leaves) < 2:
                continue
            first, other = (catalog.labels(leaf, locale) for leaf in leaves[:2])
            wrong, sold = first[-1], other[-1]
            if not wrong or not sold or literal(sold).startswith(literal(wrong) + ", "):
                continue
            evidence = f"Name: {wrong} | {field}: {sold} | {assortment}: {' / '.join(other[:-1])}"
            if context.agreement.inspect(canonical_fields(evidence)).reason != "title and ordered variant disagree":
                continue
            if supported_variant(evidence, context, leaves[1]):
                raise ValueError("A known conflict between two equally specific captions was cleared")
            count[locale] += 1
    if len(count) != len(catalog.languages) or set(count.values()) != {5}:
        raise ValueError("The complete conflict control panel could not be registered")
    return count


def compare(config, catalog, profile, context):
    position = FEATURES.index("typed_field_conflict")
    metrics_by_scope, changed = {}, []
    for name, location in config["receipts"].items():
        archive = read_json(ROOT / location)
        if archive["catalog"] != catalog.version:
            raise ValueError("The archived comparison uses a different catalogue")
        source = {row["id"]: row for row in rows(archive["panel"])}
        cases, current, proposed, counts = [], [], [], Counter()
        for score in rows(archive["accepted"]):
            record = source[score["id"]]
            if any(score[key] != record[key] for key in ("group", "expected", "menu", "language")):
                raise ValueError("The confidence projection was given a different source article")
            leaf = score["prediction"]
            if not leaf:
                continue
            status = choice_status(record, leaf) if name in config["partial_scopes"] else (
                "exact" if record["expected"] == leaf else "known_wrong")
            before = record["evidence"]
            evidence = confidence_evidence(before, terms) if profile.pasted_supplier_fields else before
            values = list(features(evidence, score["menu"], score["scores"], score["answer"], catalog,
                                   terms, product_fields, context))
            baseline = profile.probability(values)
            if archive.get("confidence_profile") == profile.identifier and score["confidence"] != baseline:
                raise ValueError("The baseline score did not match the signed profile")
            if values[position] and supported_variant(evidence, context, leaf):
                values[position] = 0.0
            estimate = profile.probability(values)
            counts.update({"issued": 1, status: 1, "changed": baseline != estimate,
                           "known_wrong_increased": status == "known_wrong" and estimate > baseline})
            if baseline != estimate:
                changed.append({"scope": name, "id": score["id"], "status": status, "path": leaf,
                                "baseline": baseline, "projected": estimate, "original_evidence": before})
            if status != "unadjudicated":
                cases.append({"cohort": name, "group": score["group"], "family": leaf.rpartition("/")[0],
                              "correct": status == "exact"})
                current.append(baseline)
                proposed.append(estimate)
        metrics_by_scope[name] = {"counts": counts, "baseline": metrics(cases, current),
                                  "projected": metrics(cases, proposed)}
    return metrics_by_scope, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    _, _, catalog, _, _, profile = load_reference("cpu")
    context = ConfidenceContext(catalog, terms, TITLE_FIELDS, DESCRIPTION_FIELDS, include_inline=profile.requires_inline)
    fixed = controls(catalog, context)
    results, changes = compare(config, catalog, profile, context)
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"catalog": catalog.version, "profile": profile.identifier, "scope": "development only",
                        "known_conflicts_preserved": fixed, "cohorts": results, "changes": changes,
                        "new_model_forwards": 0, "seconds": monotonic() - started})
    update_current(phase="Compared a narrow title-variant projection of the verified confidence formula",
                   hill_metrics={"changed observed probabilities": len(changes)}, device="cpu",
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
