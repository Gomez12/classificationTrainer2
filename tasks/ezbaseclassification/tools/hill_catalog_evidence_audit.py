"""Audit current catalog class identifiability with and without assortment evidence."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows, query_weights, WeightedIndex
from catalog_coverage import CatalogPaths, LOCALIZED
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from hill_native_retrieval import merge_menu
from hill_qualified_leaf_recall import reduced_evidence
from teacher import FOLDER, PROGRESS, RELEASE, TASK, update_current


def canonical_evidence(leaf, locale, paths):
    names, _ = paths.distinct_path(leaf, locale)
    _, assortment, order, specification = LOCALIZED[locale]
    parts = names[locale]
    translated = [f"{specification} ({other}): {' / '.join(labels)}" for other, labels in names.items() if other != locale]
    parent = " / ".join(parts[:3])
    return f"Name: {parts[2]} | {order}: {parts[3]} | {assortment}: {parent}", translated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=25)
    sys.path[:0] = [str(TASK / "deliverables" / "agenttrained" / "runtime"), str(RELEASE)]
    from catalog_evidence import CaptionAgreement
    from runtime.catalog import Catalog, terms
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
    from runtime.retrieval import evidence_terms

    catalog = Catalog(ROOT / config["current_catalog"])
    valid = set(catalog.leaves)
    agreement = CaptionAgreement(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    paths = CatalogPaths(catalog)
    index = WeightedIndex(catalog, terms)
    canonical = defaultdict(Counter)
    controls = Counter()
    counts = defaultdict(Counter)
    examples = defaultdict(list)
    support = defaultdict(set)
    checked = 0
    for leaf, official in paths.paths.items():
        if monotonic() >= stop:
            raise TimeoutError("The current catalog audit exceeded its bound")
        for locale in catalog.languages:
            supplied, translations = canonical_evidence(leaf, locale, paths)
            ordinary = agreement.inspect(supplied)
            result = agreement.inspect(" | ".join([supplied, *translations]))
            if result.corroborated and result.corroborated != leaf:
                raise ValueError("A canonical caption returned a different leaf")
            canonical[locale].update({ordinary.reason: 1, "with translations": bool(result.corroborated)})
            if result.corroborated:
                support["canonical with translations"].add(leaf)
            else:
                if len(examples["canonical review"]) < 25:
                    examples["canonical review"].append({"leaf": leaf, "language": locale, "evidence": supplied,
                                                         "matches": result.paths, "reason": result.reason})
            if ordinary.corroborated:
                support["canonical standalone"].add(leaf)
            order = LOCALIZED[locale][2]
            bad = agreement.inspect(f"{supplied} | {order}: {official[locale][3]} / unsupported example token")
            if bad.corroborated is not None:
                raise ValueError("A conflicting ordered item was accepted")
            controls["conflicting_ordered_fields_rejected"] += 1
            checked += 1
    update_current(phase=f"Checked {checked:,} current catalog language signatures and matching conflict controls",
                   hill_metrics={"catalog language checks": checked, "conflict controls": checked}, device="cpu")

    def inspect_reduced():
        for row in normalized_rows(config["panel"]):
            if monotonic() >= stop:
                raise TimeoutError("The reduced caption audit exceeded its bound")
            leaf = row["expected"]
            if leaf not in valid:
                counts["all"]["removed_or_moved"] += 1
                continue
            if changes.get(leaf, False):
                counts["all"]["renamed"] += 1
                continue
            clean = reduced_evidence(row["evidence"])
            original = agreement.inspect(row["evidence"])
            reduced = agreement.inspect(clean)
            if original.corroborated and original.corroborated != leaf:
                raise ValueError("An observed input layout identified a different catalog leaf")
            decision = "unique" if reduced.paths == (leaf,) else "ambiguous" if leaf in reduced.paths else "unsupported"
            for group in ("all", f"language::{row['fixture_language']}", f"source_basis::{row['scope_evidence']}"):
                counts[group].update({"probes": 1, decision: 1, "full assortment corroborated": bool(original.corroborated)})
            support[decision].add(leaf)
            if original.corroborated:
                support["input layout"].add(leaf)
            if decision != "unique" and len(examples[decision]) < 22:
                examples[decision].append({"leaf": leaf, "evidence": clean, "matches": reduced.paths,
                                          "language": row["language"], "reason": reduced.reason})
            if decision == "unsupported":
                continue
            _, lexical = index.retrieve(evidence_terms(clean), row["language"])
            focused = index.weighted(query_weights(clean, terms), row["language"])
            menu = merge_menu(lexical[:4], focused, lexical)
            yield {**row, "original_leaf": leaf, "evidence": clean, "expected": leaf if decision == "unique" else None,
                   "kind": "exact" if decision == "unique" else "review", "caption_resolution": decision,
                   "competing_leaves": reduced.paths if decision == "ambiguous" else [],
                   "menus": {"reduced_catalog_eight": menu}}

    changes = dict.fromkeys(read_json(PROGRESS)["catalog_refresh"]["comparison"].get("changed_descriptions", ()), True)
    panel = persist(FOLDER / f"{config['id']}-reduced-panel.jsonl.gz", inspect_reduced())
    receipt = FOLDER / f"{config['id']}.json"
    report = {"current_catalog": catalog.version, "current_leaves": len(valid), "canonical_language_checks": checked,
              "canonical": canonical, "controls": controls, "physical_panel": counts, "reduced_panel": panel,
              "distinct_leaves": {key: len(values) for key, values in support.items()}, "examples": examples,
              "not_corroborated_canonical": sorted(valid - support["canonical with translations"]),
              "seconds": monotonic() - started}
    write_json(receipt, report)
    update_current(phase="Mapped which current categories have unique catalog captions under reduced evidence",
                   hill_metrics={"current_catalog_leaves": len(valid), **report["distinct_leaves"]},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)}, device="cpu")


if __name__ == "__main__":
    main()
