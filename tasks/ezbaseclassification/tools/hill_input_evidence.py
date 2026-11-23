"""Test a format-independent evidence budget for long or cluttered supplier records."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import date, datetime, time
import gzip
from itertools import islice
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from breadth_datasets import WORDS, folding
from breadth_ingestion import verified_rows, write_fixture
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, SOURCE_TASK, update_current


TITLE = {"name", "articlename", "productname", "productnaam", "title", "artikelname", "designation"}
DETAIL = {"description", "omschrijving", "description1", "beschreibung"}
DECISIVE = {"product supplied", "ordered version", "variant", "type", "material", "size",
            "materiaal", "werkstoff", "matiere", "matière", "diameter", "voltage", "montage", "installatie"}
LOW_VALUE = {"brand", "merk", "marque", "marke", "kind", "price", "prijs", "range", "group", "groep"}
BOILERPLATE = {
    "nl-NL": "Administratieve gegevens volgen per verzending. Voorraad en levertermijn kunnen per vestiging "
             "verschillen. De vermelde besteleenheid is van toepassing bij afhaling en verzending.",
    "en": "Administrative information is confirmed with the shipment. Availability and lead times may vary by branch. "
          "The stated order unit applies to collection and delivery.",
    "fr": "Les informations administratives sont confirmées lors de l'expédition. La disponibilité et le délai varient "
          "selon le site. L’unité de commande indiquée s’applique au retrait et à la livraison.",
    "de": "Verwaltungsangaben werden mit dem Versand bestätigt. Bestände und Lieferzeiten können je nach Standort "
          "abweichen. Die angegebene Bestelleinheit gilt für Abholung und Versand.",
}
MODES = ("description_ending", "late_product_field", "late_review_choices", "clean")
SUPPLIED_FIELDS = {folding(words[0]) for words in WORDS.values()}


def priority(label):
    phrase = folding(label)
    compact = phrase.replace(" ", "")
    if compact in TITLE:
        return 0
    if (phrase in DECISIVE or phrase.startswith(("variant ", "variante ", "ausführung "))
        or phrase in SUPPLIED_FIELDS):
        return 1
    if compact in DETAIL:
        return 2
    if phrase in LOW_VALUE or phrase.startswith(("shipping ", "specification", "administration ")):
        return 4
    return 3


def shorter(value, limit):
    if len(value) <= limit:
        return value
    if limit < 24:
        return value[:limit]
    midpoint = (limit - 3) // 2
    return value[:midpoint].rstrip() + " … " + value[-(limit - midpoint - 3):].lstrip()


def prioritized(record, source, location, supplier=None):
    from runtime import ingest

    if not isinstance(record, dict):
        return ingest.Product(source, location, None, supplier, "", "und", "unsupported_record")
    product_id = ingest.own_value(record, ingest.PRODUCT_KEYS)
    supplier = ingest.own_value(record, ingest.SUPPLIER_KEYS) or supplier
    declared = ingest.own_value(record, ingest.LANGUAGE_KEYS)
    skipped = ingest.PRODUCT_KEYS | ingest.SUPPLIER_KEYS | ingest.LANGUAGE_KEYS | {"categoryid", "taxonomyid"}
    evidence = []

    def collect(value, key="", depth=0):
        if depth > 12 or len(evidence) >= 75:
            return
        if isinstance(value, dict):
            for field, child in value.items():
                normalized_name = ingest.key(field)
                if normalized_name not in skipped and "classific" not in normalized_name and "classifiz" not in normalized_name:
                    collect(child, str(field), depth + 1)
        elif isinstance(value, list):
            for child in value:
                collect(child, key, depth + 1)
        elif isinstance(value, (str, int, float, date, datetime, time)) and not isinstance(value, bool):
            value = " ".join(str(value).split())
            if value:
                evidence.append((key[:80], value[:4000]))

    collect(record)
    if all(len(value) <= 480 for _, value in evidence) and sum(
        len(label) + len(value) + 5 for label, value in evidence
    ) <= 1800:
        bounded = evidence
    else:
        bounded = sorted(evidence, key=lambda row: priority(row[0]))
    chunks = []
    remaining = 1800
    for label, value in bounded:
        header = (label + ": ") if label else ""
        budget = min(480, remaining - len(header) - (3 if chunks else 0))
        if budget < min(len(value), 30):
            continue
        fragment = header + shorter(value, budget)
        remaining -= len(fragment) + (3 if chunks else 0)
        chunks.append(fragment)
    language_text = " ".join(value[:480] for _, value in evidence)
    return ingest.Product(source, location, product_id, supplier, " | ".join(chunks),
                          ingest.language_of(language_text, declared), None if product_id else "missing_product_id")


@contextmanager
def installed_reader(candidate):
    from runtime import ingest, legacy_supplier, supplier_adapters, tabular_supplier

    modules = (ingest, legacy_supplier, supplier_adapters, tabular_supplier)
    current = [module.normalized for module in modules]
    try:
        if candidate:
            for module in modules:
                module.normalized = prioritized
        yield
    finally:
        for module, original in zip(modules, current):
            module.normalized = original


def stress_case(catalog, row, position):
    mode = MODES[position % len(MODES)]
    locale = row["language"]
    example = row["input"]
    parent = catalog.nodes[row["group"]][locale]
    caption = catalog.nodes[row["expected"]][locale] if row["expected"] else None
    cue = WORDS[locale][0]
    note = f"{BOILERPLATE[locale]} " * 4
    fillers = {f"Administration {item:02}": f"{BOILERPLATE[locale]} {item:02}" for item in range(13)}
    if mode == "clean":
        fields = example
    elif caption and mode == "description_ending":
        fields = {"name": parent, "description": f"{note}{cue}: {caption}", "attributes": {}}
    elif caption:
        tag = cue if mode == "late_product_field" else WORDS[locale][1]
        fields = {"name": parent, "description": note, "attributes": {**fillers, tag: caption}}
    else:
        fields = {"name": example["name"], "description": f"{note}{example['description']}",
                  "attributes": {**fillers, **example["attributes"]}}
    return {**row, "input": fields, "stress_mode": mode,
            "review_marker": example["description"] if not caption else None}


def cues(catalog, row, product):
    if product is None or product.reason or product.product_id != row["id"]:
        return False
    targets = [row["expected"]] if row["expected"] else row["possible_leaves"]
    source = " " + folding(product.evidence) + " "
    return all(f" {folding(catalog.nodes[leaf][row['language']])} " in source for leaf in targets) and (
        row["review_marker"] is None or folding(row["review_marker"]) in source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    entry = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(entry, config, progress)
    sys.path.insert(0, str(RELEASE))
    sys.path.append(str(SOURCE_TASK / "tools"))
    from runtime.catalog import Catalog
    from runtime.supplier_input import iter_file_products

    catalog = Catalog(CATALOG)
    original = read_json(ROOT / config["development_manifest"])
    rows = verified_rows(original)
    formats = defaultdict(Counter)
    examples = []
    outcomes = Counter()
    cases = 0
    families = set()
    data = FOLDER / f"{config['id']}.jsonl.gz"
    with data.open("xb") as output, gzip.GzipFile(filename="", fileobj=output, mtime=0, compresslevel=2) as archive:
        while monotonic() < stop and (chunk := list(islice(rows, 800))):
            batches = defaultdict(list)
            for row in chunk:
                generated = stress_case(catalog, row, cases)
                batches[row["format"], row["language"]].append(generated)
                cases += 1
                families.add(row["group"])
            with TemporaryDirectory(dir=FOLDER, prefix="long-evidence-") as minute:
                folder = Path(minute)
                for (form, language), cases_by_format in batches.items():
                    path = write_fixture(cases_by_format, folder, form, language)
                    measured = []
                    for strategy in (False, True):
                        with installed_reader(strategy):
                            products = list(iter_file_products(path, path.suffix.lower()))
                        by_id = {product.product_id: product for product in products}
                        if len(products) != len(cases_by_format) or set(by_id) != {row["id"] for row in cases_by_format}:
                            outcomes["identity_or_count_mismatch"] += 1
                        measured.append(by_id)
                    for row in cases_by_format:
                        base, improved = (cues(catalog, row, arm.get(row["id"])) for arm in measured)
                        for scope in ("overall", form, row["stress_mode"], f"{form} · {row['stress_mode']}"):
                            formats[scope].update({"records": 1, "base_preserved": base, "improved_preserved": improved,
                                                   "recoveries": not base and improved, "regressions": base and not improved})
                        if base != improved and len(examples) < 20:
                            examples.append({"id": row["id"], "mode": row["stress_mode"], "format": form,
                                             "language": language, "base_preserved": base, "improved_preserved": improved,
                                             "expected": row["expected"]})
                        views = {arm: ({"evidence": item.evidence, "language": item.language} if
                                       (item := products.get(row["id"])) else None)
                                 for arm, products in zip(("original", "prioritized"), measured)}
                        archive.write((json.dumps({
                            **{key: row[key] for key in ("id", "group", "expected", "format", "kind", "stress_mode")},
                            "fixture_language": language, "views": views, "base_retained": base, "prioritized_retained": improved,
                            "possible_leaves": row.get("possible_leaves", [])}, ensure_ascii=False) + "\n").encode())
            if cases % 4000 == 0:
                update_current(phase=f"Compared both evidence policies on {cases:,} physical supplier variants",
                               ingestion_metrics=dict(formats["overall"]))
    receipt = FOLDER / f"{config['id']}.json"
    trace = {"path": data.relative_to(ROOT).as_posix(), "sha256": digest(data), "records": cases}
    write_json(receipt, {"cases": cases, "families": len(families), "outcomes": outcomes, "scopes": formats,
                         "examples": examples, "seconds": monotonic() - entry, "trace": trace})
    update_current(phase=f"Saved evidence-retention results for {cases:,} paired physical supplier variants",
                   ingestion_metrics=dict(formats["overall"]), diagnostics={"path": receipt.relative_to(ROOT).as_posix(),
                   "sha256": digest(receipt)}, device="cpu")


if __name__ == "__main__":
    main()
