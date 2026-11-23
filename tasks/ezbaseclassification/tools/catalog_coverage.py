"""Build supplier-shaped catalog coverage fixtures and an independent training supplement."""

import argparse
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from unicodedata import normalize

from breadth_datasets import WORDS
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import FORMATS
from golden_scale import parse_batch
from hill_model import assert_inputs
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, RELEASE_HASH, SOURCE_TASK, update_current
from training_scale_scope import family


LOCALES = tuple(WORDS)
GOLDEN = "all-catalog-golden-coverage-v2"
SUPPLEMENT = "all-catalog-training-supplement-v1"
LOCALIZED = {
    "nl-NL": ("Artikelomschrijving", "Assortiment", "Bestelde uitvoering", "Leveranciersspecificatie"),
    "en": ("Item description", "Assortment", "Ordered variant", "Supplier specification"),
    "fr": ("Désignation de l’article", "Assortiment", "Version commandée", "Fiche fournisseur"),
    "de": ("Artikelbezeichnung", "Sortiment", "Bestellte Ausführung", "Lieferantenspezifikation"),
}


def caption_text(value):
    """Normalize whitespace and case while preserving meaningful technical symbols."""
    return " ".join(normalize("NFKC", value).casefold().split())


class CatalogPaths:
    def __init__(self, catalog):
        self.paths = {}
        self.index = defaultdict(set)
        for leaf in sorted(catalog.leaves):
            parts = leaf.split("/")
            nodes = [catalog.nodes["/".join(parts[:depth])] for depth in range(1, 5)]
            self.paths[leaf] = {locale: tuple(node[locale] for node in nodes) for locale in LOCALES}
            for locale, path in self.paths[leaf].items():
                self.index[locale, tuple(map(caption_text, path))].add(leaf)

    def candidates(self, paths):
        return set.intersection(*(self.index[locale, tuple(map(caption_text, path))] for locale, path in paths.items()))

    def distinct_path(self, leaf, native):
        paths = {native: self.paths[leaf][native]}
        matches = self.candidates(paths)
        for locale in LOCALES:
            if len(matches) == 1:
                break
            path = self.paths[leaf][locale]
            reduced = matches & self.index[locale, tuple(map(caption_text, path))]
            if reduced != matches:
                paths[locale] = path
                matches = reduced
        return paths, sorted(matches)


def source_profiles(scope, inventory):
    direct, related = defaultdict(list), defaultdict(dict)
    for anchor in scope["anchors"]:
        leaf = anchor["leaf"]
        profile = (anchor["source"], anchor["locale"])
        direct[leaf].append(anchor)
        prior = related[family(leaf)].get(profile)
        if prior is None or anchor["groups"] > prior["groups"]:
            related[family(leaf)][profile] = anchor
    declared = {locale.partition("-")[0]: locale for locale in LOCALES}
    generic = [{"source": source, "locale": declared.get(item["declared_language"].partition("-")[0], "nl-NL"),
                "format": FORMATS[item["format"]], "groups": 0}
               for source, item in sorted(inventory.items()) if scope["profiles"][source]["groups"] > 0]
    return direct, {group: list(rows.values()) for group, rows in related.items()}, generic


def layout(paths, native, variant, split):
    branch, section, group, product = paths[native]
    title, assortment, order_line, spec = LOCALIZED[native]
    role = WORDS[native][0]
    extra = {f"{spec} ({language})": " / ".join(path) for language, path in paths.items() if language != native}
    if split == "golden":
        if variant == 0:
            return {"name": product, "description": f"{assortment}: {branch} / {section} / {group}",
                    "attributes": {title: product, **extra}}
        return {"name": group, "description": f"{order_line}: {product}",
                "attributes": {assortment: f"{branch} / {section} / {group}", **extra}}
    if variant == 0:
        return {"name": f"{group} — {product}", "description": f"{role}: {product} · {WORDS[native][5]}.",
                "attributes": {spec: f"{branch} / {section}", **extra}}
    return {"name": f"{section} — {group}", "description": f"{branch} · {spec}: {product}",
            "attributes": {order_line: product, **extra}}


def examples(paths, scope, inventory, blocked, parent_leaves, split):
    direct, related, generic = source_profiles(scope, inventory)
    for ordinal, leaf in enumerate(paths.paths):
        group = family(leaf)
        if split == "train" and leaf in blocked:
            continue
        if leaf in direct:
            profiles, basis = direct[leaf], "direct_category"
        elif group in related:
            profiles, basis = related[group], "observed_family"
        else:
            profiles, basis = generic, "observed_format_only"
        profiles = sorted(profiles, key=lambda shape: (-shape["groups"], shape["source"], shape["locale"]))
        if split == "train" and leaf in parent_leaves and basis == "observed_format_only":
            continue
        variants = range(1) if split == "train" and (leaf in parent_leaves or basis == "observed_format_only") else range(2)
        for variant in variants:
            offset = ordinal if basis == "observed_format_only" else 0
            profile = profiles[(offset + variant) % len(profiles)]
            if split == "golden" and variant == 1 and basis == "direct_category":
                profile = next((shape for shape in profiles if shape["locale"] == "de"), profile)
            locale = profile["locale"]
            signed_paths, candidates = paths.distinct_path(leaf, locale)
            ambiguous = len(candidates) > 1
            if split == "train" and ambiguous:
                continue
            dataset = GOLDEN if split == "golden" else SUPPLEMENT
            yield {"id": f"{dataset}-{ordinal + 1:05d}-{variant + 1}", "group": group, "format": profile["format"],
                   "language": locale, "kind": "review" if ambiguous else "exact", "source": profile["source"],
                   "layout": f"{split} source layout {variant + 1}", "split": split, "expected": None if ambiguous else leaf,
                   "rationale": ("Multiple catalog IDs share the displayed hierarchy in all four languages."
                                 if ambiguous else "The retained official captions identify one catalog path."),
                   "reference_leaf": leaf, "validation_paths": signed_paths, "possible_leaves": candidates if ambiguous else [],
                   "scope_evidence": basis, "input": layout(signed_paths, locale, variant, split)}


def validate_signatures(row, paths):
    signatures = row["validation_paths"]
    leaf = row["reference_leaf"]
    if not signatures or any(tuple(path) != paths.paths[leaf][lang] for lang, path in signatures.items()):
        raise ValueError(f"Invalid official captions for {row['id']}")
    evidence = f" {caption_text(row['evidence'])} "
    if any(f" {caption_text(label)} " not in evidence for path in signatures.values() for label in path):
        raise ValueError(f"Official path cue lost in {row['id']}")
    labels = sorted(paths.candidates(signatures))
    if row["expected"]:
        if labels != [leaf] or row["expected"] != leaf or row["possible_leaves"]:
            raise ValueError(f"Incorrect exact label in {row['id']}")
    else:
        if len(labels) < 2 or labels != row["possible_leaves"] or leaf not in labels:
            raise ValueError(f"Incorrect review labels in {row['id']}")
        for candidate in labels:
            if any(tuple(map(caption_text, paths.paths[leaf][lang])) != tuple(map(caption_text, path))
                   for lang, path in paths.paths[candidate].items()):
                raise ValueError(f"A translated caption can resolve ambiguity in {row['id']}")


def build(config, catalog, reader):
    started = monotonic()
    paths = CatalogPaths(catalog)
    scope = read_json(ROOT / config["input_scope"])
    progress = read_json(PROGRESS)
    if scope["catalog_version"] != catalog.version or scope["input_fingerprints"] != progress["input_fingerprints"]:
        raise ValueError("The prepared source scope belongs to different inputs")
    split = config["split"]
    parent_leaves = set(read_json(ROOT / config["parent_index"])["leaf_ids"]) if split == "train" else set()
    blocked = set(read_json(ROOT / config["fit_guard"])["blocked_leaves"])
    cases, normalized = [], []
    rejections = Counter()
    source = examples(paths, scope, progress["source_profile"], blocked, parent_leaves, split)
    while batch := list(islice(source, 1000)):
        with TemporaryDirectory(dir=FOLDER, prefix=f"{split}-fixtures-") as directory:
            for raw, row in parse_batch(batch, catalog, reader, Path(directory), rejections):
                row.update({key: raw[key] for key in ("split", "reference_leaf", "validation_paths")})
                validate_signatures(row, paths)
                cases.append(raw)
                normalized.append(row)
        update_current(phase=f"Round-tripped {len(cases):,} {split} cases",
                       breadth_datasets={"verified fixtures": len(cases)})
    expected_leaves = set(paths.paths) if split == "golden" else set(paths.paths) - blocked
    leaves = {row["reference_leaf"] for row in normalized}
    if rejections or split == "golden" and (leaves != expected_leaves or len(normalized) != 2 * len(leaves)):
        raise ValueError(f"Incomplete round-trip or catalog coverage: {dict(rejections)}")
    dataset = GOLDEN if split == "golden" else SUPPLEMENT
    raw_archive = persist(FOLDER / f"{dataset}-input.jsonl.gz", cases)
    normalized_archive = persist(FOLDER / f"{dataset}-normalized.jsonl.gz", normalized)
    summary = {"id": dataset, "split": split, "training_eligible": split == "train", "raw": raw_archive,
               "evidence": normalized_archive, "leaves": len(leaves),
               "family_ids": sorted({row["group"] for row in normalized}),
               "exact": sum(bool(row["expected"]) for row in normalized),
               "review_controls": sum(row["expected"] is None for row in normalized),
               "origin_counts": Counter(row["scope_evidence"] for row in normalized),
               "format_counts": Counter(row["format"] for row in normalized),
               "language_counts": Counter(row["fixture_language"] for row in normalized),
               "source_counts": Counter(row["source"] for row in normalized),
               "scope": config["input_scope"], "scope_sha256": digest(ROOT / config["input_scope"]),
               "seconds": monotonic() - started}
    receipt = FOLDER / f"{dataset}-build.json"
    write_json(receipt, summary)
    update_current(phase=f"Saved {len(normalized):,} {split} cases across {len(leaves):,} categories",
                   breadth_datasets={"verified fixtures": len(normalized), "represented leaves": len(leaves),
                                     "exact references": summary["exact"], "review controls": summary["review_controls"]},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)}, device="cpu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    if digest(RELEASE / "manifest.json") != RELEASE_HASH:
        raise ValueError("The pinned input reader changed")
    sys.path.insert(0, str(RELEASE))
    sys.path.append(str(SOURCE_TASK / "tools"))
    from runtime.catalog import Catalog
    from runtime.supplier_input import iter_file_products

    build(config, Catalog(CATALOG), iter_file_products)


if __name__ == "__main__":
    main()
