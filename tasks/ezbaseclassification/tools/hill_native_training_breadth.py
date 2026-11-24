"""Find input-grounded training candidates with explicit catalog corroboration."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import CaptionIndex, DESCRIPTION_FIELDS, FORMATS, complete_small_sources, pool_records
from hill_fresh_native import caption_anchor
from hill_model import assert_inputs, bounded_stop
from hill_native_qualifiers import role_conflicts
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current
from training_evidence_identity import training_evidence_key


def supported_label(index, direct, article, product_type, named_fields, require_additional_description):
    evidence = article["evidence"]
    supported = caption_anchor(index, evidence)
    if not supported:
        return None
    leaf, _ = supported
    product = product_type(**article)
    if direct.choose(product) == leaf:
        return leaf, "unique catalog title corroborated by the description"
    if require_additional_description:
        names, descriptions = named_fields(evidence)
        name_tokens = {token for name in names for token in name.split()}
        if not any(len(set(text.split()) - name_tokens) >= 2 for text in descriptions):
            return None
    description = " | ".join(chunk for chunk in evidence.split(" | ")
                             if chunk.partition(": ")[0].casefold() in DESCRIPTION_FIELDS)
    anchor = index.match(description)
    if anchor and anchor[0] == leaf:
        return leaf, "same unique catalog leaf in title and description"
    return None


def select_views(candidates, limit):
    by_leaf = defaultdict(list)
    for views in candidates.values():
        for rank, row in views:
            by_leaf[row["expected"]].append((rank, row))
    return [row for leaf in sorted(by_leaf)
            for _, row in sorted(by_leaf[leaf], key=lambda entry: entry[0])[:limit]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=30)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.direct_title import DirectTitle
    from runtime.ingest import Product
    from runtime.product_names import named_fields

    def signature(row):
        names, descriptions = named_fields(row["evidence"])
        return tuple(sorted(names)), tuple(sorted(descriptions))

    catalog = Catalog(CATALOG)
    caption = CaptionIndex(catalog)
    direct = DirectTitle(catalog)
    guard = read_json(ROOT / config["guard"])
    allowed = set(catalog.leaves) - set(guard["blocked_leaves"])
    protected_families = set(guard["family_ids"])
    excluded_evidence = {training_evidence_key(row)
                         for descriptor in config["protected_evidence"] for row in normalized_rows(descriptor)}
    bank = list(normalized_rows(config["synthetic_bank"]))
    bank_evidence = {training_evidence_key(row) for row in bank}
    native_signatures = {signature(row) for row in bank if row.get("training_variant") == "native caption corroborated"}
    best, counts, sources = defaultdict(list), Counter(), defaultdict(Counter)
    views_per_slot = config.get("max_views_per_source_leaf", 1)
    if views_per_slot < 1:
        raise ValueError("The per-source view count must be positive")
    seen = set()
    last = started
    for stream in (pool_records(config, progress), complete_small_sources(config, progress)):
        for source, group, article in stream:
            if monotonic() >= stop:
                raise TimeoutError("The full training-only supplier inventory scan did not finish")
            key = source, group
            if key in seen:
                raise ValueError("A source group occurred twice")
            seen.add(key)
            counts["scanned_groups"] += 1
            sources[source]["scanned_groups"] += 1
            if article["reason"] or not article["product_id"]:
                counts["invalid"] += 1
                continue
            support = supported_label(caption, direct, article, Product, named_fields,
                                      config.get("require_additional_description", False))
            if support:
                leaf, proof = support
                family = leaf.rpartition("/")[0]
                evidence = article["evidence"]
                if leaf not in allowed or family in protected_families:
                    counts["protected_label_or_alias"] += 1
                    continue
                identity = training_evidence_key(article)
                if identity in excluded_evidence or identity in bank_evidence or signature(article) in native_signatures:
                    counts["existing_or_protected_evidence"] += 1
                    continue
                if role_conflicts({"evidence": evidence}, catalog.nodes[leaf].values()):
                    counts["role_conflict"] += 1
                    continue
                counts["corroborated_groups"] += 1
                sources[source]["corroborated_groups"] += 1
                location = sha256(f"{source}|{group}".encode()).hexdigest()
                lang = article["language"]
                format_name = FORMATS[progress["source_profile"][source]["format"]]
                row = {
                    "id": f"native-training-{location[:26]}", "group": family, "expected": leaf,
                    "format": format_name, "kind": "catalog-corroborated native article",
                    "source": source, "layout": "native supplier export", "scope_evidence": proof,
                    "evidence": evidence, "language": lang,
                    "fixture_language": lang if lang != "und" else "und",
                    "possible_leaves": [], "cues_preserved": True, "training_variant": "native caption corroborated",
                    "source_group_sha256": location,
                }
                priority = sha256(f"{config['seed']}|{location}".encode()).digest()
                slot = leaf, source, lang
                best[slot].append((priority, row))
                best[slot].sort(key=lambda value: value[0])
                del best[slot][views_per_slot:]
            if monotonic() - last >= 25:
                last = monotonic()
                update_current(phase=f"Audited {len(seen):,} actual supplier groups for admissible training evidence",
                               breadth_datasets=dict(counts), device="cpu")

    selected = select_views(best, config["max_views_per_leaf"])
    unique = {}
    for row in selected:
        identity = training_evidence_key(row)
        if config.get("require_additional_description"):
            identity = signature(row)
        if identity not in unique:
            unique[identity] = row
    retained = list(unique.values())
    archive = persist(FOLDER / f"{config['id']}-native-training.jsonl.gz", retained)
    output = FOLDER / f"{config['id']}.json"
    report = {
        "dataset": archive, "counts": counts, "profiles": sources, "rows_retained": len(retained),
        "families": len({row["group"] for row in retained}), "leaves": len({row["expected"] for row in retained}),
        "sources": Counter(row["source"] for row in retained), "formats": Counter(row["format"] for row in retained),
        "languages": Counter(row["fixture_language"] for row in retained), "seconds": monotonic() - started,
    }
    if config.get("combine_with_original"):
        original = config["synthetic_bank"]
        combined = persist(FOLDER / f"{config['id']}-combined-training.jsonl.gz", (*bank, *retained))
        report["combined"] = {**combined, "parent_normalized": original}
    write_json(output, report)
    update_current(phase=f"Found {len(retained):,} corroborated native training examples across {report['families']:,} families",
                   breadth_datasets={**counts, "training candidates": len(retained), "positive families": report["families"],
                                     "positive categories": report["leaves"]}, device="cpu",
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
