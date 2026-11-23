"""Generate a census-scale catalog curriculum and freeze independent Golden Synthetic records."""

from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from framework.datasets.registry import validate_split_groups
from framework.methodology.state import digest, write_json
from teacher import CATALOG, FOLDER, TASK

GOLDEN = TASK / "datasets/checkdata/goldensynthetic/teacher-breadth-v1.tsv"
GOLDEN_MANIFEST = GOLDEN.with_suffix(".manifest.json")
TRAINING = FOLDER / "catalog-curriculum-v1.jsonl.gz"
TRAINING_MANIFEST = TASK / "datasets/syntheticdata/catalog-curriculum-v1.manifest.json"
LOCALES = ("nl-NL", "fr", "en", "de")
PROFILES = {
    "nl-NL": ("Te bestellen artikel", "Artikelomschrijving", "Uitvoering", "Levering per stuk"),
    "fr": ("Article fourni", "Description article", "Type", "Unité de vente à la pièce"),
    "en": ("Supplied item", "Article description", "Type", "Order unit one item"),
    "de": ("Gelieferter Artikel", "Artikelbeschreibung", "Ausführung", "Verkaufseinheit Stück"),
}


def read_golden(catalog):
    with GOLDEN.open(encoding="utf-8", newline="") as source:
        cases = list(csv.DictReader(source, delimiter="\t"))
    for n, row in enumerate(cases, 1):
        expected = row["expected"]
        if expected and (expected.count("/") != 3 or expected not in catalog.nodes):
            raise ValueError(f"Unknown Golden Synthetic leaf in row {n}")
        if row["split"] not in {"development", "confirmation"} or row["language"] not in LOCALES:
            raise ValueError(f"Unknown evaluation split or language in row {n}")
        row.update(id=f"SYN-{n:03}", group=expected.rsplit("/", 1)[0] if expected else f"review-{n}",
                   label_status="verified_synthetic" if expected else "verified_synthetic_review")
    validate_split_groups(
        {split: [row for row in cases if row["split"] == split] for split in ("development", "confirmation")},
        lambda row: (row["group"], (row["title"], row["evidence"])),
    )
    return cases


def export_products(cases, parse):
    """Exercise the pinned runtime on real files in five input formats."""
    formats = defaultdict(list)
    for row in cases:
        formats[row["format"]].append({
            "ProductId": row["id"], "Language": row["language"],
            "Name": row["title"], "Description": row["evidence"],
        })
    products = {}
    with TemporaryDirectory(dir=FOLDER, prefix="evaluation-") as directory:
        for kind, records in formats.items():
            path = Path(directory) / f"golden.{kind}"
            if kind == "json":
                path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
            elif kind == "tsv":
                with path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(records[0]), delimiter="\t")
                    writer.writeheader()
                    writer.writerows(records)
            elif kind == "xml":
                document = ET.Element("Products")
                for fields in records:
                    article = ET.SubElement(document, "Product")
                    for name, value in fields.items():
                        ET.SubElement(article, name).text = value
                ET.ElementTree(document).write(path, encoding="utf-8", xml_declaration=True)
            elif kind == "xlsx":
                from openpyxl import Workbook
                workbook = Workbook()
                workbook.active.append(list(records[0]))
                for item in records:
                    workbook.active.append(list(item.values()))
                workbook.save(path)
                workbook.close()
            elif kind == "zip":
                with ZipFile(path, "w") as archive:
                    archive.writestr("products.json", json.dumps(records, ensure_ascii=False))
            else:
                raise ValueError(f"Unknown evaluation fixture format: {kind}")
            parsed = list(parse(path, path.suffix))
            ids = {item.product_id for item in parsed}
            if ids != {row["ProductId"] for row in records} or len(parsed) != len(records) or any(item.reason for item in parsed):
                raise ValueError(f"The pinned parser did not preserve these {kind} test records")
            products.update((item.product_id, item) for item in parsed)
    return products


def freeze_golden(cases, products):
    splits = {}
    for name in ("development", "confirmation"):
        subset = [row for row in cases if row["split"] == name]
        known = [row for row in subset if row["expected"]]
        splits[name] = {
            "records": len(subset), "exact": len(known), "review_controls": len(subset) - len(known),
            "families": len({row["group"] for row in known}),
            "branches": len({row["expected"].split("/")[0] for row in known}),
            "languages": Counter(row["language"] for row in subset),
            "formats": Counter(row["format"] for row in subset),
            "parsed": sum(row["id"] in products for row in subset),
        }
    manifest = {
        "id": "teacher-breadth-v1", "path": GOLDEN.relative_to(TASK).as_posix(), "sha256": digest(GOLDEN),
        "catalog_sha256": digest(CATALOG), "source": "Teacher-authored multilingual product evidence verified against catalog",
        "split": "golden_synthetic", "labels_are_real_world": False,
        "label_rationale": "Each exact record gives the sold item and defining variant in its text; empty references are controls with missing identity or variant evidence.",
        "splits": splits,
    }
    write_json(GOLDEN_MANIFEST, manifest)


def evidence_for(catalog, leaf, language, template):
    parent = leaf.rsplit("/", 1)[0]
    item, description, category, pack = PROFILES[language]
    title = catalog.nodes[leaf][language]
    family = catalog.nodes[parent][language]
    return (
        f"ArticleName: {title} | Description: {item}. {pack}. | Type: {family}",
        f"Description: {title} | SpecificationHeader: {family} | Specification 1: {item}",
        f"Name: {title} | {description}: {item}; {category} {family}.",
        f"ArticleName: {family} | Description: {title} | Specification: {pack}.",
    )[template]


def build_training(catalog, cases, target):
    blocked = {row["group"] for row in cases}
    held_labels = {catalog.nodes[row["expected"]][locale].casefold()
                   for row in cases if row["expected"] for locale in LOCALES}
    leaves = [leaf for leaf in catalog.leaves if not any(
        catalog.nodes[leaf][locale].casefold() in held_labels for locale in LOCALES
    ) and leaf.rsplit("/", 1)[0] not in blocked]
    if len(leaves) * len(LOCALES) * 4 < target:
        raise ValueError("The current catalog cannot support this target with distinct records")
    languages, formats, scopes = Counter(), Counter(), Counter()
    payload = sha256()
    count = 0
    families, included, seen = set(), set(), set()
    signatures = Counter((locale, catalog.nodes[leaf][locale].casefold(),
                          catalog.nodes[leaf.rsplit("/", 1)[0]][locale].casefold())
                         for leaf in catalog.leaves for locale in LOCALES)
    representations = ("table", "webshop-xml", "named-fields", "legacy-xml")
    with TRAINING.open("xb") as output:
        with gzip.GzipFile(filename="", fileobj=output, mode="wb", compresslevel=2, mtime=0) as stream:
            for template in range(4):
                for locale in LOCALES:
                    for leaf in leaves:
                        if count >= target:
                            break
                        group = leaf.rsplit("/", 1)[0]
                        signature = (locale, catalog.nodes[leaf][locale].casefold(),
                                     catalog.nodes[group][locale].casefold())
                        evidence = evidence_for(catalog, leaf, locale, template)
                        if signatures[signature] != 1 or evidence in seen:
                            continue
                        seen.add(evidence)
                        record = {"id": f"SCALE-{count + 1:06}", "family": group, "expected": leaf,
                                  "language": locale, "representation": representations[template],
                                  "evidence": evidence}
                        row = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                        payload.update(row)
                        stream.write(row)
                        families.add(group)
                        included.add(leaf)
                        languages[locale] += 1
                        formats[representations[template]] += 1
                        scopes[leaf.split("/")[0]] += 1
                        count += 1
    if count != target:
        raise ValueError(f"Only {count:,} distinct unambiguous training records were available")
    manifest = {
        "id": "catalog-curriculum-v1", "path": TRAINING.relative_to(TASK.parents[1]).as_posix(),
        "sha256": digest(TRAINING), "payload_sha256": payload.hexdigest(), "version": "1",
        "split": "train", "records": count, "target": target,
        "target_basis": "10% of source article count, rounded up",
        "families": len(families), "leaves": len(included), "branches": len(scopes),
        "languages": languages, "representations": formats, "records_by_branch": scopes,
        "catalog_sha256": digest(CATALOG), "golden_sha256": digest(GOLDEN),
        "excluded_golden_families": sorted(blocked - {value for value in blocked if value.startswith("review-")}),
        "origin": "Official multilingual leaves and generic field templates reflecting the observed supplier formats.",
        "label_status": "catalog_grounded_synthetic",
        "retrieval": "Rebuild using the same official catalog, protected Golden Synthetic file, and profile target.",
        "limitations": ["Records are simple catalog-caption variants; hundreds of thousands of independent product groups are not implied.",
                        "Coverage across all exporter-specific terminology and product roles still needs validation."],
    }
    write_json(TRAINING_MANIFEST, manifest)
    return manifest
