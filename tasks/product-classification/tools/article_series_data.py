"""Draft family-disjoint articles whose surrounding series contains competing variants."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from catalog_breadth_data import Catalog, paraphrase, registered_families
from framework.datasets.registry import validate_split_groups
from framework.methodology.state import digest, write_json
from variant_role_data import catalog_contrasts


STEM = "catalog-article-series-v1"
SEED = 2026112047
QUOTAS = {"training": 16, "development": 4, "confirmation": 5}
COPY = {
    "nl-NL": {
        "variant": "Uitvoering",
        "exact": ("Geleverd per stuk uit de werkplaatsvoorraad. De uitvoering is {variant}.",
                  "Dit artikelnummer levert de {name}. Bij deze regel hoort de opgegeven uitvoering.",
                  "{name} voor montage en onderhoud. Artikeluitvoering {variant}."),
        "note": ("De andere uitvoering in deze serie is {alternate}. De serie-informatie geldt voor meerdere artikelen.",
                 "De overzichtsfoto toont ook de uitvoering {alternate}. Raadpleeg de specifieke artikelregel.",
                 "Het assortiment bevat meerdere uitvoeringen, waaronder {alternate}."),
        "uncertain": ("De leveringsregel noemt het type {name}. Welke uitvoering is geleverd staat nog open.",
                      "Het artikelregister bevat twee verschillende uitvoeringen voor deze regel. De keuze ontbreekt.",
                      "De afbeelding en bestelregel komen uit verschillende versies. De verkochte uitvoering is onbekend."),
        "both": "In het assortiment zijn {variant} en {alternate} beschikbaar.",
    },
    "en": {
        "variant": "Variant",
        "exact": ("Supplied as one stock item in the {variant} configuration.",
                  "This order line supplies the {name}. The structured variant applies to this item.",
                  "{name} for workshop service. Item configuration {variant}."),
        "note": ("The line also includes a {alternate} version. This series section covers several reference numbers.",
                 "The overview photograph also shows the {alternate} model. Check the individual item entry.",
                 "The range includes multiple versions, such as {alternate}."),
        "uncertain": ("This order line mentions a {name}. The actual delivery configuration is unknown.",
                      "Two stock records give distinct variants for the same order. The final selection is unrecorded.",
                      "The sales line and photo come from different revisions. The supplied version remains unconfirmed."),
        "both": "The series includes both {variant} and {alternate}.",
    },
    "fr": {
        "variant": "Exécution",
        "exact": ("Livraison à l'unité, exécution {variant}.",
                  "Cette ligne concerne l'article {name}. L'exécution du produit figure dans la colonne dédiée.",
                  "{name} pour l'atelier. Exécution de la référence {variant}."),
        "note": ("L'autre exécution de la gamme est {alternate}. Cette notice concerne plusieurs références.",
                 "La photo d'ensemble présente également l'option {alternate}. Consulter la fiche de référence.",
                 "La gamme regroupe plusieurs modèles, dont {alternate}."),
        "uncertain": ("La ligne mentionne {name}, mais l'exécution livrée reste inconnue.",
                      "Deux fiches indiquent des exécutions différentes. La variante commandée reste à confirmer.",
                      "La ligne de vente et le visuel proviennent de versions différentes. Le détail de la livraison est manquant."),
        "both": "La gamme contient les options {variant} et {alternate}.",
    },
    "de": {
        "variant": "Ausführung",
        "exact": ("Lieferung als Einzelposition in der Ausführung {variant}.",
                  "Diese Bestellposition bezeichnet {name}. Die erfasste Ausführung gehört zu diesem Artikel.",
                  "{name} für den Werkstattservice. Die Ausführung lautet {variant}."),
        "note": ("Die Baureihe umfasst auch {alternate}. Die Serienbeschreibung gilt für mehrere Artikelnummern.",
                 "Die Übersichtsabbildung zeigt auch die Variante {alternate}. Maßgeblich ist die einzelne Artikelposition.",
                 "Weitere Ausführungen, darunter {alternate}, sind in der Baureihe verfügbar."),
        "uncertain": ("Die Bestellzeile nennt {name}. Welche Ausführung geliefert wird, bleibt unklar.",
                      "Zwei Einträge nennen verschiedene Ausführungen. Die gelieferte Variante ist unbekannt.",
                      "Bestellzeile und Foto verwenden unterschiedliche Fassungen. Der Lieferumfang ist nicht bestätigt."),
        "both": "Zur Baureihe gehören {variant} und {alternate}.",
    },
}


def example(catalog, split, number, family, locale, selected, other, *, review, rng):
    path, _, role, variant = selected
    _, _, _, alternative = other
    copy = COPY[locale]
    role, variant, alternate = (paraphrase(value, locale) for value in (role, variant, alternative))
    values = {"name": role, "variant": variant, "alternate": alternate}
    context = copy["both"].format(**values) if review else rng.choice(copy["note"]).format(**values)
    choices = copy["uncertain"] if review else copy["exact"]
    description = rng.choice(choices).format(**values)
    attributes = {"SpecificationHeader": context}
    if not review:
        attributes[copy["variant"]] = variant
    format = rng.choice(("zip", "zip", "xlsx", "json", "xml") if locale == "nl-NL" else ("json", "xml", "zip"))
    identifier = f"SYN-ARTICLE-SERIES-{split.upper()}-{number:04}"
    key = sha256(json.dumps((role, description, attributes), sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return {
        "id": identifier, "group": family, "catalog_family": family,
        "segment": catalog.nodes[family.split("/", 1)[0]]["nl-NL"],
        "format": format, "language": locale, "source_profile": "supplier-article-series-variants",
        "expected": None if review else path, "label_status": "synthetic",
        "evidence_case": "unresolved_variant" if review else "explicit_variant_with_series_context",
        "evidence_key": key,
        "input": {"ProductId": identifier, "Language": locale, "name": role, "description": description,
                  "attributes": attributes},
        "rationale": ("The series has two available variants and the supplied variant is explicitly unresolved."
                      if review else "The item role and declared article-specific variant identify the leaf; the sibling belongs to the series context."),
    }


def build(catalog, excluded):
    rng = Random(SEED)
    result = {split: [] for split in QUOTAS}
    for _, branches in sorted(catalog_contrasts(catalog, excluded).items()):
        families = list(branches)
        rng.shuffle(families)
        for offset in range(max(QUOTAS.values())):
            for split, limit in QUOTAS.items():
                if offset >= limit or not families:
                    continue
                family = families.pop()
                available = branches[family]
                dutch = [item for item in available if item[0] == "nl-NL"]
                assignments = dutch if dutch and rng.randrange(5) < 3 else available
                locale, choices = rng.choice(assignments)
                first, second = rng.sample(choices, 2)
                if first[1] == second[1]:
                    raise ValueError("A variant pair needs distinct catalog differentiators")
                rows = result[split]
                rows.append(example(catalog, split, len(rows) + 1, family, locale, first, second, review=False, rng=rng))
                if offset % 4 == 1:
                    rows.append(example(catalog, split, len(rows) + 1, family, locale, second, first, review=True, rng=rng))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--excluded-families", type=Path)
    config = parser.parse_args()
    catalog = Catalog(config.catalog)
    outputs = {split: config.output / f"{STEM}-{split}.jsonl" for split in QUOTAS}
    if config.excluded_families:
        excluded_inventory = json.loads(config.excluded_families.read_text())
        if excluded_inventory["catalog_sha256"] != digest(config.catalog):
            raise ValueError("Excluded families use another catalog")
        excluded = set(excluded_inventory["families"])
    else:
        excluded = registered_families(outputs)
    exclusion_file = config.output / f"{STEM}-excluded-families.json"
    write_json(exclusion_file, {"catalog_sha256": digest(config.catalog), "families": sorted(excluded)})
    sets = build(catalog, excluded)
    validate_split_groups(sets, lambda row: (row["group"], row["evidence_key"]))
    for split, rows in sets.items():
        groups = {row["group"] for row in rows}
        if not groups or groups.intersection(excluded):
            raise ValueError("Synthetic families did not remain independent")
        path = outputs[split]
        with path.open("x", encoding="utf-8") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        write_json(path.with_suffix(".manifest.json"), {
            "id": path.stem, "version": "1.0.0", "split": "train" if split == "training" else split,
            "source": "Fictional article references and variants from the pinned EZ-base catalog",
            "seed": SEED, "records": len(rows), "record_count": len(rows), "groups": len(groups), "families": len(groups),
            "eligible": sum(row["expected"] is not None for row in rows), "catalog_version": catalog.version,
            "catalog_sha256": digest(config.catalog), "sha256": digest(path), "generator_sha256": digest(Path(__file__)),
            "exclusions_sha256": digest(exclusion_file), "branches": len({group.split("/", 1)[0] for group in groups}),
            "languages": dict(Counter(row["language"] for row in rows)),
            "formats": dict(Counter(row["format"] for row in rows)),
        })


if __name__ == "__main__":
    main()
