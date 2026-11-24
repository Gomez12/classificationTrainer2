"""Freeze matched supplier-shaped fixtures for sold items and reference-only context."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from breadth_datasets import WORDS, folding, make_review, order
from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_scale import parse_batch
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import candidate_menus, record_measure
from hill_panels import menu_views
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, SOURCE_TASK, update_current


def catalog_families(catalog):
    families = defaultdict(list)
    for leaf in catalog.leaves:
        families[leaf.rpartition("/")[0]].append(leaf)
    return families


def fixture_pairs(anchors, catalog, config):
    families = catalog_families(catalog)
    by_family = defaultdict(list)
    for row in anchors:
        if row["expected"] and row["scope_evidence"] in {"direct_category", "observed_family"}:
            by_family[row["group"]].append(row)
    selected = set()
    ordered = sorted(by_family, key=lambda group: order(config["seed"], group))
    for split, n in config["split_families"].items():
        languages = [lang for lang, count in config["language_units"].items() for _ in range(count)]
        if len(languages) != n:
            raise ValueError("The field stress locale quotas must match the split family count")
        for ordinal, language in enumerate(languages, 1):
            for group in ordered:
                if group in selected or len(families[group]) < 2:
                    continue
                reference = min(by_family[group], key=lambda row: (row["fixture_language"] != language,
                                                                  order(config["seed"], row["id"])))
                leaf = reference["expected"]
                words = set(folding(catalog.nodes[leaf][language]).split())
                candidates = [x for x in families[group] if x != leaf and
                              set(folding(catalog.nodes[x][language]).split()) != words]
                if not candidates:
                    continue
                def sibling_priority(candidate):
                    terms = set(folding(catalog.nodes[candidate][language]).split())
                    return len(words & terms) / len(words | terms), order(config["seed"], candidate)

                neighbor = max(candidates, key=sibling_priority)
                selected.add(group)
                break
            else:
                raise ValueError("Insufficient protected groups with distinct sibling captions")
            supply, _, _, _, unit, _, _, _, reference_header = WORDS[language]
            product = catalog.nodes[leaf][language]
            sibling = catalog.nodes[neighbor][language]
            name = catalog.nodes[group][language]
            variants = ("clean", "reference_first")
            for case in variants:
                description = unit if case == "clean" else f"{reference_header}: {sibling}."
                fixture = {"group": group, "expected": leaf, "language": language, "kind": "exact",
                           "input": {"name": name, "description": description, "attributes": {supply: product}},
                           "rationale": "The ordered-item field supplies the authoritative leaf caption."}
                yield tagged(fixture, reference, split, ordinal, case, neighbor)
            if ordinal % 5 == 0:
                fixture = make_review(catalog, group, (leaf, neighbor), language, 0, ordinal)
                yield tagged(fixture, reference, split, ordinal, "unspecified_variant", neighbor)


def tagged(fixture, profile, split, ordinal, case, other):
    return {**fixture, "id": f"reference-context-{split}-{ordinal:04}-{case}",
            "format": profile["format"], "source": profile["source"], "layout": "supplier reference contrast",
            "scope_evidence": profile["scope_evidence"], "split": split, "scenario": case, "other_leaf": other}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=25)
    sys.path.insert(0, str(RELEASE))
    sys.path.append(str(SOURCE_TASK / "tools"))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields
    from runtime.supplier_input import iter_file_products

    catalog = Catalog(CATALOG)
    guard = read_json(ROOT / config["fit_guard"])
    excluded = set()
    for descriptor in config["excluded_panels"]:
        for row in normalized_rows(descriptor):
            excluded.add(row["group"])
            if row["expected"]:
                excluded.add(row["expected"].rpartition("/")[0])
    eligible = set(guard["family_ids"]) - excluded
    rows = (row for row in normalized_rows(config["source"]) if row["group"] in eligible)
    fixtures = list(fixture_pairs(rows, catalog, config))
    rejections = Counter()
    evidence = defaultdict(list)
    with TemporaryDirectory(dir=FOLDER, prefix="reference-context-fixtures-") as work:
        for raw, row in parse_batch(fixtures, catalog, iter_file_products, Path(work), rejections):
            evidence[raw["split"]].append({**row, "scenario": raw["scenario"], "other_leaf": raw["other_leaf"]})
    if rejections or sum(map(len, evidence.values())) != len(fixtures):
        raise ValueError(f"Supplier readers did not preserve complete comparison evidence: {dict(rejections)}")
    index, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    role = RoleRetrieval(catalog, lexical, "role_chars")
    panels = {}
    for split, records in evidence.items():
        metrics, archived = defaultdict(Counter), []
        for row in records:
            if monotonic() >= stop:
                raise TimeoutError("The reference-context candidate lists did not finish")
            menus = menu_views(index, row, terms, evidence_terms)
            fused = candidate_menus(row, menus, lexical, role, product_fields)["fused_eight"]
            m = metrics[row["scenario"]]
            record_measure(m, fused, fused, row["expected"])
            m["distractor_offered"] += row["other_leaf"] in fused
            archived.append({"id": row["id"], "menus": {"fused_eight": fused}})
        names = f"{config['id']}-{split}"
        panels[split] = {"panel": persist(FOLDER / f"{names}-evidence.jsonl.gz", records),
                         "menus": persist(FOLDER / f"{names}-menus.jsonl.gz", archived),
                         "groups": len({row["group"] for row in records}), "metrics": metrics,
                         "locales": Counter(row["fixture_language"] for row in records),
                         "formats": Counter(row["format"] for row in records)}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"panels": panels,
                        "raw": persist(FOLDER / f"{config['id']}-fixtures.jsonl.gz", fixtures),
                        "seconds": monotonic() - started})
    update_current(phase=f"Froze {len(fixtures)} round-tripped sold-item and compatibility fixtures",
                   breadth_datasets={"reference-context fixtures": len(fixtures)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
