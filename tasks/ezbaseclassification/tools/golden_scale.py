"""Prepare a source-constrained Golden Synthetic comparison panel with frozen labels."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from breadth_datasets import WORDS, folding, make_exact, make_review, order
from breadth_ingestion import expected_cues, write_fixture
from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, RELEASE_HASH, SOURCE_TASK, update_current


DATASET = "dirtyinput-grounded-golden-55k-v1"
NORMALIZED = f"{DATASET}-normalized.jsonl.gz"
PACKING = {
    "nl-NL": ("Het artikelnummer op deze regel bepaalt de geleverde uitvoering.",
              "De verpakkingsinformatie hoort bij de verzending en wordt apart bijgehouden."),
    "en": ("The supplied variant is the one specified on this order line.",
           "Packaging details are recorded with the shipment."),
    "fr": ("La version fournie correspond à la ligne de commande.",
           "Les informations sur l'emballage sont enregistrées à l'expédition."),
    "de": ("Geliefert wird die in dieser Bestellposition genannte Ausführung.",
           "Die Angaben zur Verpackung werden beim Versand erfasst."),
}


def evidence_key(row):
    values = (folding(section) for section in row["evidence"].split(" | ")
              if section.partition(": ")[0].casefold() not in {"brand", "merk", "marque", "marke"})
    return sha256("|".join(values).encode()).digest()


def workbook_anchors(scope, config, catalog, progress):
    earlier = read_json(ROOT / config["workbook_scope_reference"])
    origins = read_json(ROOT / earlier["origin"]["path"])["panels"]["native"]["provenance"]["origins"]
    workbook = "247jeans.xlsx"
    hashes = {item["input_sha256"] for item in origins if item["source"] == workbook}
    if hashes != {progress["input_fingerprints"][f"DirtyInputData/{workbook}"]}:
        raise ValueError("Prior workbook references have a different source fingerprint")
    blocked = set(scope["blocked_families"])
    leaves = Counter(row["expected"] for row in normalized_rows(earlier["evidence"])
                     if row["source"] == workbook and row["kind"] == "provisional_exact" and row["expected"]
                     and row["expected"].rpartition("/")[0] not in blocked)
    if not leaves:
        raise ValueError("No eligible workbook scope remained")
    for leaf, count in sorted(leaves.items()):
        if leaf not in catalog.leaves or "nl-NL" not in catalog.nodes[leaf]:
            raise ValueError("The workbook scope category lacks a catalog label")
        yield {"source": workbook, "leaf": leaf, "locale": "nl-NL", "format": "supplier-xlsx",
               "group_count": count, "lengths": {}, "scope_evidence": "previous workbook review"}


def family_order(rows, seed, family_key):
    groups = defaultdict(deque)
    sorted_rows = sorted(rows, key=lambda row: order(seed, json.dumps(row, sort_keys=True, ensure_ascii=False)))
    for row in sorted_rows:
        groups[family_key(row)].append(row)
    pending = deque(sorted(groups, key=lambda family: order(seed, family)))
    while pending:
        family = pending.popleft()
        yield groups[family].popleft()
        if groups[family]:
            pending.append(family)


def examples(catalog, anchors, seed, review=False):
    by_scope = defaultdict(list)
    for row in anchors:
        by_scope[(row["source"], row["locale"], row["leaf"].rpartition("/")[0])].append(row)
    if review:
        candidates = []
        for (_, locale, family), related in by_scope.items():
            for left, right in combinations(related, 2):
                if folding(catalog.nodes[left["leaf"]][locale]) != folding(catalog.nodes[right["leaf"]][locale]):
                    candidates.append((family, left, right["leaf"]))
        source = list(family_order(candidates, seed, lambda item: item[0]))
    else:
        source = list(family_order(anchors, seed, lambda row: row["leaf"].rpartition("/")[0]))
    for variant in range(48):
        for position, sample in enumerate(source):
            if review:
                family, anchor, second = sample
            else:
                anchor = sample
                family = anchor["leaf"].rpartition("/")[0]
            leaf, locale = anchor["leaf"], anchor["locale"]
            qualifiers = WORDS[locale]
            packing = PACKING[locale]
            shape = (variant + position) % 12
            place = variant // 12
            if review:
                alternatives = [leaf, second] if shape % 2 else [second, leaf]
                row = make_review(catalog, family, alternatives, locale, shape, position)
                fields = row["input"]
                if shape % 3 == 1:
                    fields["name"] = catalog.nodes[family][locale]
                elif shape % 3 == 2:
                    fields["name"] = f"{catalog.nodes[family][locale]} — {qualifiers[6]}"
                if place in {1, 3}:
                    fields["description"] = f"{packing[1]} {fields['description']}"
                if place in {2, 3}:
                    fields["attributes"]["SpecificationHeader"] = qualifiers[4]
            else:
                siblings = by_scope[(anchor["source"], locale, family)]
                neighbor = next((item["leaf"] for item in siblings if item["leaf"] != leaf), None)
                row = make_exact(catalog, leaf, locale, shape, position, neighbor)
                fields = row["input"]
                if place == 1:
                    fields["description"] = f"{packing[0]} {fields['description']}"
                elif place == 2:
                    fields["attributes"] = {"SpecificationHeader": packing[1], **fields["attributes"]}
                    fields["description"] = f"{fields['description']} {qualifiers[4]}."
                elif place == 3:
                    # Keep the supplied item in a structured property while the title names the range.
                    fields["attributes"][qualifiers[0]] = catalog.nodes[leaf][locale]
                    fields["name"] = catalog.nodes[family][locale]
                    fields["description"] = f"{fields['description']} {packing[1]}"
            row.update(format=anchor["format"], layout="supplier export", source=anchor["source"],
                       scope_evidence=anchor.get("scope_evidence", "unique source caption"))
            yield row


def parse_batch(batch, catalog, reader, folder, rejected):
    batches = defaultdict(list)
    for row in batch:
        batches[row["format"], row["language"]].append(row)
    for (format_name, locale), cases in batches.items():
        path = write_fixture(cases, folder, format_name, locale)
        expected = {row["id"]: row for row in cases}
        seen = set()
        for product in reader(path, path.suffix.lower()):
            row = expected.get(product.product_id)
            if product.reason or row is None or product.product_id in seen:
                raise ValueError(f"Supplier fixture did not preserve a unique valid identity: {product.location}")
            seen.add(product.product_id)
            if not expected_cues(catalog, row, product):
                rejected["cue_loss"] += 1
                continue
            normalized = {key: row[key] for key in ("id", "group", "format", "kind", "source", "layout",
                                                    "expected", "rationale", "scope_evidence")}
            normalized.update(evidence=product.evidence, language=product.language, fixture_language=locale,
                              possible_leaves=row.get("possible_leaves", []), cues_preserved=True)
            yield row, normalized
        if seen != set(expected):
            raise ValueError(f"Supplier fixture lost {len(set(expected) - seen)} product identifiers")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    if digest(RELEASE / "manifest.json") != RELEASE_HASH:
        raise ValueError("The sealed input readers changed")
    progress = read_json(PROGRESS)
    started = monotonic()
    sys.path.insert(0, str(RELEASE))
    sys.path.append(str(SOURCE_TASK / "tools"))
    from runtime.catalog import Catalog
    from runtime.supplier_input import iter_file_products

    catalog = Catalog(CATALOG)
    scope_path = ROOT / config["input_scope"]
    scope = read_json(scope_path)
    anchors = [*scope["anchors"], *workbook_anchors(scope, config, catalog, progress)]
    protected_rows = set()
    for descriptor in config["protected_evidence"]:
        protected_rows.update(evidence_key(row) for row in normalized_rows(descriptor))
    seen = set()
    cases, normalized_cases = [], []
    counts, rejected = Counter(), Counter()
    for kind, count, review in (("exact", config["exact_target"], False), ("review", config["review_target"], True)):
        source = examples(catalog, anchors, config["seed"], review)
        while counts[kind] < count:
            batch = []
            for row in source:
                counts["generated"] += 1
                row.update(id=f"{DATASET}-{counts['generated']:06d}", split="development")
                batch.append(row)
                if len(batch) >= 1250:
                    break
            if not batch:
                raise ValueError(f"Only {counts[kind]:,} unique {kind} examples were available from the input scope")
            with TemporaryDirectory(dir=FOLDER, prefix="golden-assets-") as work:
                for row, normalized in parse_batch(batch, catalog, iter_file_products, Path(work), rejected):
                    key = evidence_key(normalized)
                    if key in protected_rows:
                        rejected["protected_evidence"] += 1
                    elif key in seen:
                        rejected["duplicate_evidence"] += 1
                    elif counts[kind] < count:
                        seen.add(key)
                        cases.append(row)
                        normalized_cases.append(normalized)
                        counts[kind] += 1
            if counts["generated"] % 5000 == 0:
                update_current(phase=f"Prepared {len(cases):,} unique labeled examples through real readers",
                               breadth_datasets={"exact references": counts["exact"], "review controls": counts["review"]})
    blocked = set(scope["blocked_families"])
    families = {row["group"] for row in cases}
    if families & blocked or set(progress["source_profile"]) != {row["source"] for row in cases}:
        raise ValueError("The completed panel must cover the original inputs and stay outside blocked families")

    raw = persist(FOLDER / f"{DATASET}-source-shaped.jsonl.gz", cases)
    normalized = persist(FOLDER / NORMALIZED, normalized_cases)
    reference = FOLDER / "golden-scale-dataset.json"
    report = {"id": DATASET, "version": "1", "split": "development", "records": len(cases), "exact": counts["exact"],
              "review_controls": counts["review"], "independent_families": len(families), "family_ids": sorted(families),
              "leaves": len({row["expected"] for row in cases if row["expected"]}),
              "formats": Counter(row["format"] for row in cases), "languages": Counter(row["language"] for row in cases),
              "sources": Counter(row["source"] for row in cases), "rejections": rejected, "scope_groups_inspected": scope["records"],
              "catalog_version": catalog.version, "catalog_sha256": digest(CATALOG), "labels_are_real_world": False,
              "training_eligible": False, "source_scope": {"path": config["input_scope"], "sha256": digest(scope_path)},
              "source_hashes": progress["input_fingerprints"], "raw_fixtures": raw, "normalized": normalized,
              "seed": config["seed"], "seconds": monotonic() - started}
    write_json(reference, report)
    update_current(phase=f"Verified {len(cases):,} catalog-labeled synthetic records for future matched evaluation",
                   breadth_datasets={"exact references": counts["exact"], "review controls": counts["review"],
                                     "independent catalog families": len(families), "source profiles": len(report["sources"])},
                   provenance={"path": reference.relative_to(ROOT).as_posix(), "sha256": digest(reference)}, device="cpu")


if __name__ == "__main__":
    main()
