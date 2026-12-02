"""Prepare fresh examples with true and misleading mentions of variant uncertainty."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.ingest import safe_parse
from runtime.retrieval import ProductSearch
from scale import export_products
from teacher_wide_breadth_dataset import FORMATS, LANGUAGES
from teacher_wide_numeric import Catalog
from teacher_wide_qualifier_pairs import choose_pairs, prepare


LABELS = {
    "en": ("The selected version is not recorded", "The brand is unknown", "An old catalogue note says",
           "Ordered variant", "Option A", "Option B"),
    "nl-NL": ("De bestelde variant is niet vermeld", "Het merk is onbekend", "Een oude catalogus vermeldt",
              "Bestelde uitvoering", "Optie A", "Optie B"),
    "de": ("Die bestellte Variante ist nicht spezifiziert", "Die Marke ist unbekannt", "Ein alter Katalog vermerkt",
           "Bestellte Ausführung", "Ausführung A", "Ausführung B"),
    "fr": ("La version commandée n’est pas indiquée", "La marque est inconnue", "Une ancienne fiche catalogue indique",
           "Version commandée", "Variante A", "Variante B"),
}


def fixture(catalog, index, cases, count, locale):
    a, b = cases
    first, second = (catalog.nodes[row["expected"]][locale] for row in cases)
    sample = dict(cases[count % 2])
    name = catalog.nodes[sample["expected"]][locale]
    uncertainty, unrelated, quote, ordered, lower, upper = LABELS[locale]
    lower = "Variant A" if locale == "nl-NL" else lower
    upper = "Variant B" if locale == "nl-NL" else upper
    offered = f"{lower}: {first} | {upper}: {second}"
    if count < 8:
        sample.update(expected="", condition="unresolved-order", title=sample["title"],
                      evidence=f"{uncertainty}. | {offered}",
                      rationale="This source explicitly leaves the supplied choice open between two valid catalog leaves.")
    elif count < 14:
        sample.update(condition="typed-selection", title=sample["title"],
                      evidence=f"{uncertainty}. | {offered} | {ordered}: {name}",
                      rationale="An explicit structured order field identifies the sold item despite generic descriptive text.")
    elif count < 19:
        sample.update(condition="unknown-brand", title=name, evidence=f"{unrelated}. | {offered}",
                      rationale="The brand is unresolved and the sold-item title supplies the exact variant.")
    else:
        sample.update(condition="quoted-documentation", title=name, evidence=f'{quote} “{uncertainty}”. | {offered}',
                      rationale="A quoted historical statement is separate from the complete current article title.")
    sample["format"] = FORMATS[index % len(FORMATS)]
    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for filename, checksum in config["inputs"].items():
        if digest(ROOT / filename) != checksum:
            raise ValueError(f"Input changed: {filename}")
    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    search = ProductSearch(catalog)
    blocked = set(read_json(ROOT / config["exclusions"])["family_ids"])
    for file in config["prior_panels"]:
        source = read_json(ROOT / file)
        if isinstance(source, dict):
            source = source["candidates"]
        blocked.update(row["family"] for row in source)
    available = {leaf for leaf in catalog.leaves if leaf.rsplit("/", 1)[0] not in blocked}
    selected = choose_pairs(catalog, available, LANGUAGES, config["seed"], 144)
    prepared = prepare(search, catalog, selected, set(catalog.leaves), config["seed"], "order-boundary", False)
    quotas = Counter()
    rows = []
    for first, second in zip(prepared[::2], prepared[1::2], strict=True):
        locale = first["language"]
        if quotas[locale] < 24:
            rows.append(fixture(catalog, len(rows), (first, second), quotas[locale], locale))
            quotas[locale] += 1
    if len(rows) != 96 or len({row["family"] for row in rows}) != 96:
        raise ValueError("The expected language quotas or independent families are missing")
    formats = export_products(rows, lambda path, suffix: safe_parse(path.read_bytes(), path.name, suffix))
    for row in rows:
        product = formats[row["id"]]
        if not product.evidence or product.language != row["language"]:
            raise ValueError("The parsed fixture lost source facts or language")
        row["evidence"] = product.evidence
    board = ROOT / config["output"]
    write_json(board, rows)
    write_json(ROOT / config["receipt"], {
        "scope": "Matched catalog-grounded challenge of exact order-uncertainty semantics.",
        "examples": len(rows), "languages": quotas, "conditions": Counter(row["condition"] for row in rows),
        "formats": Counter(row["format"] for row in rows), "outside_previous_families": True,
        "board": config["output"], "sha256": digest(board), "seconds": perf_counter() - started,
    })


if __name__ == "__main__":
    main()
