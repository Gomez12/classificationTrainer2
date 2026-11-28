"""Freeze new protected cases with both order evidence and excluded sibling captions."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

from breadth_datasets import WORDS
from breadth_retrieval import normalized_rows
from catalog_coverage import CatalogPaths, LOCALIZED
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_evidence_audit import canonical_evidence
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_explicit_reference_projection import excluded_caption_projection
from hill_model import assert_inputs, bounded_stop, diversity_order
from hill_prepare_order_conflict_panel import variants
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import CaptionAgreement
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_order_conflict import incompatible_ordered_variants
from teacher import FOLDER, PROGRESS, RELEASE, update_current


EXCLUDED = "exclude a separately listed catalog sibling"
CONFLICT = "discordant explicit orders despite exclusion"
ORDINARY = "ordinary exact order with no excluded sibling"


def fixture(row, plan, catalog, paths, agreement, ordinal):
    target, locale = row["expected"], row["fixture_language"]
    text, additional = canonical_evidence(target, locale, paths)
    if agreement.inspect(text).corroborated != target:
        text = " | ".join([text, *additional])
    sibling = row["contrasts"][0]
    caption = catalog.labels(sibling, locale)[-1]
    if plan != ORDINARY:
        separately = f"Description: {WORDS[locale][-1]}: {caption}."
        text = f"{separately} | {text}" if ordinal % 2 else f"{text} | {separately}"
    if plan == CONFLICT:
        text += f" | Description: {LOCALIZED[locale][2]}: {caption}"
    projected, supported = excluded_caption_projection(text, row["menu"], catalog, agreement)
    conflict = plan == CONFLICT
    if (incompatible_ordered_variants(text, agreement) != conflict or
            (projected != text) != (plan == EXCLUDED) or
            (not conflict and agreement.inspect(text).corroborated != target) or
            (plan == EXCLUDED and supported != target)):
        raise ValueError("The protected case did not preserve its independent supplied evidence")
    return {**row, "id": f"mixed-context-confirmation-{ordinal:04d}", "source_case_id": row["id"],
            "expected": None if conflict else target, "kind": "review" if conflict else "exact",
            "evidence": text, "challenger_evidence": projected, "language": locale,
            "format": "synthetic normalized supplier order evidence", "scope_evidence": plan,
            "possible_leaves": [target, sibling] if conflict else [], "required_distractors": [sibling]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=25)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS

    catalog = Catalog(ROOT / config["current_catalog"])
    paths = CatalogPaths(catalog)
    agreement = CaptionAgreement(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    checkpoint = verify_checkpoint(config["adapter"])
    occupied = {row["group"] for row in read_json(checkpoint / "training.json")["events"]}
    for descriptor in config["excluded_panels"]:
        for row in normalized_rows(descriptor):
            occupied.add(row["group"])
            if contrast := row.get("contrast_group"):
                occupied.add(contrast)
    pool = []
    for row in normalized_rows(config["source"]):
        key, locale = row["expected"], row["fixture_language"]
        if row["partition"] != "protected model evaluation" or row["group"] in occupied or not key:
            continue
        if not all(catalog.labels(key, locale)) or set(row["menu"]) - catalog.nodes.keys():
            continue
        if not (siblings := variants(row, catalog, agreement)):
            continue
        primary, extras = canonical_evidence(key, locale, paths)
        text = primary if agreement.inspect(primary).corroborated == key else " | ".join([primary, *extras])
        for sibling in siblings:
            caption = catalog.labels(sibling, locale)[-1]
            trial = f"{text} | Description: {WORDS[locale][-1]}: {caption}."
            if caption and excluded_caption_projection(trial, row["menu"], catalog, agreement)[1] == key:
                pool.append({**row, "contrasts": [sibling]})
                break
    panes = {}
    ordinal = 0
    for offset, (part, quotas) in enumerate(config["parts"].items()):
        rows = []
        for step, (mode, size) in enumerate(quotas.items()):
            chosen = diversity_order(pool, size, config["seed"] + offset * len(quotas) + step, occupied)
            if len(chosen) != size:
                raise ValueError(f"Insufficient independently protected product families for {part} {mode}")
            occupied.update(row["group"] for row in chosen)
            for row in chosen:
                if monotonic() >= stop:
                    raise TimeoutError("The mixed context confirmation did not finish freezing")
                ordinal += 1
                rows.append(fixture(row, mode, catalog, paths, agreement, ordinal))
        verify_panel_exposure({row["id"]: row for row in rows}, checkpoint)
        pane = persist(FOLDER / f"{config['id']}-{part}.jsonl.gz", rows)
        panes[part] = {"panel": pane, "groups": len({row["group"] for row in rows}),
                       "scope": Counter(row["scope_evidence"] for row in rows),
                       "languages": Counter(row["language"] for row in rows)}
    report = FOLDER / f"{config['id']}.json"
    write_json(report, {"catalog": catalog.version, "parts": panes, "training_eligible": False,
                        "total_cases": ordinal, "seconds": monotonic() - started})
    update_current(phase="Froze new disjoint product families with independently checked mixed-order evidence",
                   hill_metrics={key: val["groups"] for key, val in panes.items()}, device="cpu",
                   provenance={"path": report.relative_to(ROOT).as_posix(), "sha256": digest(report)})


if __name__ == "__main__":
    main()
