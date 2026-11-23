"""Measure input-supported training scope after excluding evaluation families and aliases."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from breadth_datasets import folding
from breadth_inventory import profile_text
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import CaptionIndex, FORMATS, complete_small_sources, pool_records
from golden_scale import evidence_key
from hill_model import assert_inputs
from scale import read_golden
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current


def family(leaf):
    return leaf.rpartition("/")[0]


def partition_guards(config, catalog):
    protected = {row["group"] for row in read_golden(catalog) if row["expected"]}
    for path in config["evaluation_manifests"]:
        document = read_json(ROOT / path)
        protected.update(document.get("family_ids", document.get("reserved_families", [])))
    evidence = set()
    for descriptor in config["evaluation_evidence"]:
        for row in normalized_rows(descriptor):
            if row.get("expected"):
                protected.add(family(row["expected"]))
            evidence.add(evidence_key(row))
    blocked_terms = {folding(text) for leaf in catalog.leaves if family(leaf) in protected
                     for text in catalog.nodes[leaf].values()}
    blocked_leaves = {leaf for leaf in catalog.leaves if family(leaf) in protected or
                      any(folding(text) in blocked_terms for text in catalog.nodes[leaf].values())}
    return protected, blocked_leaves, evidence


def inherited_reason(row, allowed, formats, blocked_leaves, held_evidence, accepted):
    labels = [row["expected"]] if row["expected"] else row["possible_leaves"]
    if not labels or any(leaf in blocked_leaves for leaf in labels):
        return "protected_category_or_alias"
    if any(leaf not in allowed for leaf in labels):
        return "outside_observed_category_scope"
    if row["format"] not in formats:
        return "outside_observed_formats"
    if evidence_key(row) in held_evidence:
        return "protected_evidence"
    if evidence_key(row) in accepted:
        return "repeated_evidence"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    started = monotonic()
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(CATALOG)
    index = CaptionIndex(catalog)
    protected, blocked, held_evidence = partition_guards(config, catalog)
    anchors = defaultdict(Counter)
    source_counts = defaultdict(Counter)
    observed = set()
    last_report = started
    for source_rows in (pool_records(config, progress), complete_small_sources(config, progress)):
        for name, key, article in source_rows:
            if (name, key) in observed:
                raise ValueError("Duplicate supplier group in the scope scan")
            observed.add((name, key))
            counts = source_counts[name]
            counts["source_groups"] += 1
            if article["reason"] or not article["product_id"]:
                counts["input_errors"] += 1
                continue
            match = index.match(article["evidence"])
            if not match:
                continue
            leaf, locales = match
            counts["caption_matches"] += 1
            if leaf in blocked:
                counts["protected_matches"] += 1
                continue
            supported = {locale.partition("-")[0]: locale for locale in catalog.nodes[leaf]}
            locale = supported.get(article["language"].partition("-")[0])
            locale = locale or supported.get(progress["source_profile"][name]["declared_language"].partition("-")[0])
            if not locale and len(locales) == 1:
                locale = next(iter(locales))
            if not locale:
                counts["uncertain_locale"] += 1
                continue
            _, span = profile_text(article["evidence"])
            anchors[(name, leaf, locale)][span] += 1
            counts["training_scope_matches"] += 1
            if monotonic() - last_report > 12:
                last_report = monotonic()
                update_current(phase=f"Reviewed {len(observed):,} supplier groups for training scope",
                               breadth_profile={"real supplier groups inspected": len(observed),
                                                "eligible source and category anchors": len(anchors)})
    rows = [{"source": name, "leaf": leaf, "language": language,
             "format": FORMATS[progress["source_profile"][name]["format"]],
             "lengths": lengths, "scope_count": sum(lengths.values())}
            for (name, leaf, language), lengths in sorted(anchors.items())]
    allowed = {r["leaf"] for r in rows}
    formats = {r["format"] for r in rows}
    retained, rejected, accepted = Counter(), Counter(), set()
    for row in normalized_rows(config["parent"]):
        reason = inherited_reason(row, allowed, formats, blocked, held_evidence, accepted)
        if reason:
            rejected[reason] += 1
        else:
            accepted.add(evidence_key(row))
            retained["exact" if row["expected"] else "review"] += 1
    report = {"real_groups": len(observed), "sources": source_counts,
              "eligible_families": len({family(leaf) for leaf in allowed}),
              "eligible_leaves": len(allowed), "anchors": rows, "protected_families": sorted(protected),
              "blocked_leaves": sorted(blocked), "parent_retained": retained, "parent_rejected": rejected,
              "seconds": monotonic() - started}
    receipt = FOLDER / "training-scope.json"
    write_json(receipt, report)
    update_current(phase="Confirmed input-supported categories and checked the previous training pool",
                   breadth_profile={"real supplier groups inspected": len(observed),
                                    "eligible train families": report["eligible_families"],
                                    "eligible train categories": len(allowed),
                                    "retained prior cases": sum(retained.values())},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)}, device="cpu")


if __name__ == "__main__":
    main()
