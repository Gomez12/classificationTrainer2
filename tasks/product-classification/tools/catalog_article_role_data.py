"""Generate catalog-grounded contrasts between the supplied article and adjacent product roles."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from catalog_breadth_data import Catalog, LANGUAGES, TASK, eligible_groups, paraphrase, registered_families, terms
from framework.datasets.registry import read_jsonl, validate_split_groups
from framework.methodology.state import digest, read_json, write_json


STEM = "catalog-article-role-v2"
QUOTAS = {"training": 7, "development": 2, "confirmation": 3}
SEED = 2026112050
COPY = {
    "nl-NL": {
        "variant": "Geleverde uitvoering", "reference": "Afgebeelde referentie", "delivery": "Leveringsregel",
        "order": "Los leverbaar", "unknown": "Artikelregel onvolledig",
        "stock": ("Op voorraad als afzonderlijke artikelregel.", "Levering per eenheid.", "Levering zoals gespecificeerd."),
        "related": ("De seriepagina toont ook {other} uit dezelfde assortimentsgroep.",
                    "De overzichtsfoto gebruikt {other} als referentie.",
                    "Het genoemde vergelijkingsartikel is {other}."),
        "uncertain": ("De titel en de pakbon noemen verschillende artikelen. Het geleverde artikel is niet bevestigd.",
                      "In de bestelregel is geen artikel gekozen uit de getoonde producten."),
    },
    "en": {
        "variant": "Supplied variant", "reference": "Illustrated reference", "delivery": "Delivery line",
        "order": "Separately stocked item", "unknown": "Unresolved stock line",
        "stock": ("Available as a separate stock line.", "Supplied per sales unit.", "Delivery as specified."),
        "related": ("The range page also shows {other} in this assortment.",
                    "The overview photograph uses {other} as a reference.",
                    "The listed comparison item is {other}."),
        "uncertain": ("The title and packing list name different products. The delivered article is unconfirmed.",
                      "The order gives no selection from the illustrated products."),
    },
    "fr": {
        "variant": "Variante livrée", "reference": "Référence illustrée", "delivery": "Ligne de livraison",
        "order": "Article en stock séparément", "unknown": "Ligne article indéterminée",
        "stock": ("Disponible comme référence séparée.", "Livré par unité de vente.", "Livraison selon la fiche."),
        "related": ("La page de gamme montre aussi {other} dans cet assortiment.",
                    "La vue d’ensemble utilise {other} comme référence.",
                    "L’article de comparaison indiqué est {other}."),
        "uncertain": ("Le titre et le bon d’expédition nomment des articles différents. L’article livré reste à confirmer.",
                      "La commande ne précise pas lequel des articles illustrés est retenu."),
    },
    "de": {
        "variant": "Gelieferte Ausführung", "reference": "Abgebildete Referenz", "delivery": "Lieferposition",
        "order": "Separat erhältlicher Artikel", "unknown": "Ungeklärte Bestellposition",
        "stock": ("Als separate Lagerposition verfügbar.", "Lieferung je Verkaufseinheit.", "Lieferung laut Ausführung."),
        "related": ("Die Sortimentsseite zeigt auch {other} aus dieser Gruppe.",
                    "Die Übersichtsaufnahme verwendet {other} als Referenz.",
                    "Als Vergleichsartikel ist {other} angegeben."),
        "uncertain": ("Titel und Packliste nennen verschiedene Artikel. Der gelieferte Artikel ist nicht bestätigt.",
                      "Die Bestellung enthält keine Auswahl aus den abgebildeten Artikeln."),
    },
}


def excluded_families():
    excluded = registered_families({})
    for directory in ("syntheticdata", "checkdata/goldensynthetic", "checkdata/golden"):
        for source in (TASK / "datasets" / directory).glob("*.jsonl"):
            for row in read_jsonl(source):
                excluded.update(row.get("catalog_families", ()))
                if family := row.get("catalog_family"):
                    excluded.add(family)
    return excluded


def role_terms(label):
    return {term.removesuffix("s") for term in terms(label.partition(",")[0]) if len(term) > 3}


def branch_pairs(catalog, excluded, rng):
    """Pair separately identified roles using shared terms within one catalog sub-branch."""
    for branch, groups in sorted(eligible_groups(catalog, excluded).items()):
        representatives = defaultdict(list)
        for family, leaves in sorted(groups.items()):
            choices = [(path, languages, role_terms(catalog.nodes[path].get("en", "")))
                       for path, languages in sorted(leaves)]
            choices = [item for item in choices if len(item[2]) >= 2]
            rng.shuffle(choices)
            if choices:
                subbranch = family.rsplit("/", 1)[0]
                representatives[subbranch].append(choices[0])
        pairs = []
        for group in representatives.values():
            rng.shuffle(group)
            remaining = set(range(len(group)))
            for index, first in enumerate(group):
                if index not in remaining:
                    continue
                possible = [(other, second) for other, second in enumerate(group) if other in remaining and other != index
                            and len(set(first[1]).intersection(second[1])) >= 2 and first[2] & second[2]
                            and first[2] - second[2] and second[2] - first[2]]
                if possible:
                    other, second = max(possible, key=lambda item: len(first[2] & item[1][2]))
                    remaining.remove(index)
                    remaining.remove(other)
                    pairs.append((first, second))
        rng.shuffle(pairs)
        if pairs:
            yield branch, pairs


def article(catalog, split, index, pair, locale, kind, rng):
    primary, secondary = pair if kind != "description_role" else pair[::-1]
    main, related = (entry[0] for entry in (primary, secondary))
    families = sorted(path.rsplit("/", 1)[0] for path in (main, related))
    source = COPY[locale]
    full_name = paraphrase(catalog.nodes[main][locale], locale)
    other_name = paraphrase(catalog.nodes[related][locale], locale)
    name, _, variant = full_name.partition(",")
    context = rng.choice(source["related"]).format(other=other_name)
    attributes = {"SpecificationHeader": context}
    expected = main
    if kind == "unresolved_role":
        expected = None
        name = source["unknown"]
        description = rng.choice(source["uncertain"])
        attributes[source["reference"]] = f"{full_name} / {other_name}"
    else:
        description = rng.choice(source["stock"])
        if variant:
            attributes[source["variant"]] = variant.strip()
        if kind == "description_role":
            name, description = source["order"], f"{full_name}. {description}"
            attributes[source["reference"]] = other_name
        else:
            attributes[source["delivery"]] = name
    options = ("zip", "zip", "json", "xml", "xlsx") if locale == "nl-NL" else ("json", "xml")
    identity = f"SYN-ARTICLE-ROLE-V2-{split.upper()}-{index:04}"
    source_fields = name, description, attributes
    evidence = json.dumps(source_fields, ensure_ascii=False, sort_keys=True).encode()
    return {
        "id": identity, "group": "+".join(families), "catalog_family": main.rsplit("/", 1)[0],
        "catalog_families": families, "segment": catalog.nodes[main.split("/", 1)[0]]["nl-NL"],
        "format": rng.choice(options), "language": locale, "source_profile": "supplier-article-and-adjacent-role",
        "expected": expected, "label_status": "synthetic", "evidence_case": kind,
        "evidence_key": sha256(evidence).hexdigest(),
        "input": {"ProductId": identity, "Language": locale, "name": name, "description": description,
                  "attributes": attributes},
        "rationale": ("The supplier fields leave the role of the delivered item unresolved." if not expected else
                      "The supplied title or description specifies the actual sales line. The neighboring role is contextual."),
    }


def produce(catalog, excluded):
    rng = Random(SEED)
    splits = {name: [] for name in QUOTAS}
    locale_counts = {name: Counter() for name in QUOTAS}
    for _, pairs in branch_pairs(catalog, excluded, rng):
        for slot in range(max(QUOTAS.values())):
            for split, quota in QUOTAS.items():
                if slot >= quota or not pairs:
                    continue
                pair = pairs.pop()
                common = [locale for locale in LANGUAGES if all(locale in entry[1] for entry in pair)]
                locale = min(common, key=lambda value: (locale_counts[split][value] / (2 if value == "nl-NL" else 1),
                                                        LANGUAGES.index(value)))
                locale_counts[split][locale] += 1
                cases = ["title_role", "description_role"]
                if sum(locale_counts[split].values()) % 3 == 1:
                    cases.append("unresolved_role")
                for kind in cases:
                    rows = splits[split]
                    rows.append(article(catalog, split, len(rows) + 1, pair, locale, kind, rng))
    validate_split_groups(splits, lambda row: (*row["catalog_families"], row["group"], row["evidence_key"]))
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--excluded-families", type=Path)
    args = parser.parse_args()
    catalog = Catalog(args.catalog)
    catalog_hash = digest(args.catalog)
    if args.excluded_families:
        inventory = read_json(args.excluded_families)
        if inventory["catalog_sha256"] != catalog_hash:
            raise ValueError("Exclusion inventory belongs to another catalog")
        excluded = set(inventory["families"])
    else:
        excluded = excluded_families()
    splits = produce(catalog, excluded)
    exclusion_path = args.output / f"{STEM}-excluded-families.json"
    if exclusion_path.exists():
        raise FileExistsError(exclusion_path)
    write_json(exclusion_path, {"catalog_sha256": catalog_hash, "families": sorted(excluded)})
    for split, rows in splits.items():
        if not rows:
            raise ValueError(f"No catalog-supported pairs for the {split} split")
        path = args.output / f"{STEM}-{split}.jsonl"
        with path.open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        write_json(path.with_suffix(".manifest.json"), {
            "id": path.stem, "version": "2.0.0", "split": "train" if split == "training" else split, "seed": SEED,
            "record_count": len(rows), "records": len(rows), "eligible": sum(row["expected"] is not None for row in rows),
            "groups": len({row["group"] for row in rows}),
            "families": len({family for row in rows for family in row["catalog_families"]}),
            "branches": len({row["segment"] for row in rows}),
            "formats": dict(Counter(row["format"] for row in rows)), "languages": dict(Counter(row["language"] for row in rows)),
            "catalog_version": catalog.version, "catalog_sha256": catalog_hash, "sha256": digest(path),
            "generator_sha256": digest(Path(__file__)), "exclusions_sha256": digest(exclusion_path),
            "origin": "Fictional supplier article and neighboring catalog roles on independent families.",
        })


if __name__ == "__main__":
    main()
