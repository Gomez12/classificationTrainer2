"""Freeze family-disjoint conflicts and consistent multilingual order cases."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from catalog_coverage import CatalogPaths, LOCALIZED
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_evidence_audit import canonical_evidence
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs, bounded_stop, diversity_order
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import CaptionAgreement, literal
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_order_conflict import incompatible_ordered_variants
from teacher import FOLDER, PROGRESS, RELEASE, update_current


def variants(row, catalog, agreement):
    target = row["expected"]
    if not target or target not in row["menu"]:
        return ()
    locale = row["fixture_language"]
    title = literal(catalog.labels(target, locale)[-1])
    originals = agreement.items[title]
    return tuple(path for path in row["menu"] if path.rpartition("/")[0] == row["group"] and path != target
                 and originals.isdisjoint(agreement.items[literal(catalog.labels(path, locale)[-1])]))


def fixed_case(row, mode, catalog, paths, agreement, ordinal):
    target = row["expected"]
    locale = row["fixture_language"]
    evidence, localized = canonical_evidence(target, locale, paths)
    if agreement.inspect(evidence).corroborated != target:
        evidence = " | ".join([evidence, *localized])
    if agreement.inspect(evidence).corroborated != target:
        raise ValueError("The original hierarchy fails to corroborate its exact label")
    conflict = mode == "two conflicting order fields"
    if conflict:
        alternative = row["contrast_leaves"][0]
        title = catalog.labels(alternative, locale)[-1]
        evidence += f" | {LOCALIZED[locale][2]}: {title}"
    elif mode == "two consistent translated order fields":
        other = next(lang for lang in catalog.languages if lang != locale and literal(catalog.labels(target, lang)[-1])
                     != literal(catalog.labels(target, locale)[-1]))
        evidence += f" | {LOCALIZED[other][2]}: {catalog.labels(target, other)[-1]}"
    if incompatible_ordered_variants(evidence, agreement) != conflict:
        raise ValueError("The order fields fail the catalog disjointness check")
    return {**row, "id": f"protected-order-context-{ordinal:04d}", "source_id": row["id"],
            "expected": None if conflict else target, "kind": "review" if conflict else "exact",
            "language": locale, "format": "synthetic normalized supplier evidence", "evidence": evidence,
            "original_evidence": evidence, "scope_evidence": mode,
            "rationale": "Disjoint ordered variants with no correction identified" if conflict else
                         "The specified variants identify the same catalog item"}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(cli.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=20)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS

    catalog = Catalog(ROOT / config["current_catalog"])
    paths = CatalogPaths(catalog)
    agreement = CaptionAgreement(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    checkpoint = verify_checkpoint(config["adapter"])
    train_groups = {row["group"] for row in read_json(checkpoint / "training.json")["events"]}
    excluded = set(train_groups)
    for descriptor in config["excluded_panels"]:
        excluded.update(row["group"] for row in normalized_rows(descriptor))
    pool = []
    for row in normalized_rows(config["source"]):
        if row["group"] in excluded or row["partition"] != "protected model evaluation":
            continue
        siblings = variants(row, catalog, agreement)
        if siblings:
            pool.append({**row, "contrast_leaves": siblings})
    chosen = []
    for stage, (mode, size) in enumerate(config["quotas"].items()):
        scope = pool
        if mode == "two consistent translated order fields":
            scope = [row for row in pool if len(set(map(literal, catalog.nodes[row["expected"]].values()))) > 1]
        rows = diversity_order(scope, size, config["seed"] + stage, excluded)
        if len(rows) != size:
            raise ValueError(f"The guarded catalog lacks enough cases for {mode}")
        excluded.update(row["group"] for row in rows)
        for row in rows:
            if monotonic() >= stop:
                raise TimeoutError("The protected order-conflict panel could not be fully frozen")
            chosen.append(fixed_case(row, mode, catalog, paths, agreement, len(chosen) + 1))
    verify_panel_exposure({row["id"]: row for row in chosen}, checkpoint)
    assert len({row["group"] for row in chosen}) == len(chosen)
    panel = persist(FOLDER / f"{config['id']}-panel.jsonl.gz", chosen)
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"catalog": catalog.version, "panel": panel, "training_eligible": False,
                      "source": config["source"], "scopes": Counter(row["scope_evidence"] for row in chosen),
                      "languages": Counter(row["language"] for row in chosen), "seconds": monotonic() - started})
    update_current(phase=f"Froze {panel['records']} independent ordered-variant cases",
                   breadth_datasets={"frozen product groups": len(chosen)},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
