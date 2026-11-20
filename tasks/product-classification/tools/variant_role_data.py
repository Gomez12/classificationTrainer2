"""Build disjoint trade-product variants from explicit catalog differentiators."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re

from catalog_breadth_data import Catalog, LANGUAGES, TASK, paraphrase, registered_families, terms
from framework.datasets.registry import validate_split_groups
from framework.methodology.state import digest, write_json


STEM = "catalog-variant-roles-v1"
SEED = 2026112001
QUOTAS = {"training": 26, "development": 5, "confirmation": 5}
LANGUAGE = {
    "nl-NL": ("Uitvoering", "Geleverd artikel", "Varianten uit twee versies", "Afgebeelde optie"),
    "en": ("Variant", "Item on this order", "Variants carried from two revisions", "Illustrated option"),
    "fr": ("Exécution", "Article livré", "Variantes reprises de deux révisions", "Option illustrée"),
    "de": ("Ausführung", "Gelieferter Artikel", "Varianten aus zwei Revisionen", "Abgebildete Variante"),
}
COPY = {
    "nl-NL": ("{name} uit de magazijnlijst. De uitvoering staat in de afzonderlijke kolom.",
              "{name} voor de werkplaats. De eigenschappen hieronder gelden voor dit artikelnummer.",
              "{name}. De twee bronversies spreken elkaar tegen. De geleverde uitvoering is nog niet vastgesteld."),
    "en": ("{name} on the warehouse list. See the separate field for the variant of this line.",
           "{name} for the workshop. The properties below apply to this order line.",
           "{name}. Two versions of the source disagree about the variant. The supply has not been confirmed."),
    "fr": ("{name} du fichier magasin. La variante figure dans la colonne séparée.",
           "{name} pour l'atelier. Les propriétés indiquées s'appliquent à la référence commandée.",
           "{name}. Deux versions de la fiche donnent des variantes incompatibles. La pièce livrée reste à confirmer."),
    "de": ("{name} aus der Lagerliste. Die Ausführung steht in der separaten Spalte.",
           "{name} für die Werkstatt. Die Eigenschaften gelten für die ausgewählte Bestellposition.",
           "{name}. Zwei Fassungen nennen verschiedene Varianten. Die tatsächliche Ausführung bleibt offen."),
}
GENERIC = re.compile(r"^(?:overig|divers|miscellaneous|other|accessoire|accessory|zubehör|toebehoren)\w*$", re.I)


def parts(label):
    name, separator, variant = label.partition(",")
    if not separator or not name or not variant.strip() or GENERIC.fullmatch(name.strip()):
        return None
    head = tuple(terms(name))
    qualifier = tuple(terms(variant))
    if not head or not qualifier or len(name) < 5 or len(variant) > 74:
        return None
    return (head, qualifier), (name.strip(), variant.strip())


def catalog_contrasts(catalog, excluded):
    distinct = defaultdict(set)
    grouped = defaultdict(lambda: defaultdict(list))
    for leaf in catalog.leaves:
        family = leaf.rsplit("/", 1)[0]
        for language, label in catalog.nodes[leaf].items():
            if language not in LANGUAGES or not (entry := parts(label)):
                continue
            (head, qualifier), (name, variant) = entry
            distinct[language, head, qualifier].add(leaf)
            if family not in excluded:
                grouped[family][language, head].append((leaf, qualifier, name, variant))
    categories = defaultdict(dict)
    for family, entries in sorted(grouped.items()):
        choices = []
        for (language, head), options in sorted(entries.items()):
            valid = [v for v in options if len(distinct[language, head, v[1]]) == 1]
            if len(valid) >= 2:
                choices.append((language, sorted(valid)))
        if choices:
            categories[family.split("/", 1)[0]][family] = choices
    return categories


def product(catalog, split, order, family, locale, target, sibling, negative, rng):
    path, _, name, variant = target
    name = paraphrase(name, locale)
    variant = paraphrase(variant, locale)
    field, delivered, conflict, illustrated = LANGUAGE[locale]
    description = COPY[locale][2 if negative else rng.randrange(2)].format(name=name)
    attrs = {delivered: name}
    if negative:
        attrs[conflict] = f"{variant} / {paraphrase(sibling[3], locale)}"
    else:
        attrs[field] = variant
        if rng.randrange(3) == 0:
            attrs[illustrated] = paraphrase(sibling[3], locale)
    attrs["Sales unit"] = rng.choice(("1 PCE", "5 PCE", "1 SET", "10 PCE"))
    article = f"SYN-VARIANTS-V1-{split.upper()}-{order:04}"
    evidence_key = sha256(json.dumps((name, description, attrs), ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return {"id": article, "group": family, "catalog_family": family, "segment": catalog.nodes[family.split('/')[0]]["nl-NL"],
            "format": rng.choice(("json", "xml", "xlsx") if locale == "nl-NL" else ("json", "xml")),
            "language": locale, "source_profile": "catalog-variant-role-contrasts", "expected": None if negative else path,
            "label_status": "synthetic", "evidence_case": "conflicting_variants" if negative else "explicit_variant_field",
            "evidence_key": evidence_key, "input": {"ProductId": article, "Language": locale, "name": name,
                                                      "description": description, "attributes": attrs},
            "rationale": ("The article role is stated but its two variant descriptions conflict and the supplied variant is unresolved."
                          if negative else "The sold article role and explicit technical variant together identify the unique supplied catalog item.")}


def build(catalog, excluded):
    rng = Random(SEED)
    splits = {name: [] for name in QUOTAS}
    for _, groups in sorted(catalog_contrasts(catalog, excluded).items()):
        families = list(groups)
        rng.shuffle(families)
        for slot in range(max(QUOTAS.values())):
            for split, quota in QUOTAS.items():
                if not families or slot >= quota:
                    continue
                family = families.pop()
                locale, choices = rng.choice(groups[family])
                a, b = rng.sample(choices, 2)
                data = splits[split]
                data.append(product(catalog, split, len(data) + 1, family, locale, a, b, False, rng))
                if slot % 4 == 0:
                    data.append(product(catalog, split, len(data) + 1, family, locale, b, a, True, rng))
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--excluded-families", type=Path)
    args = parser.parse_args()
    catalog = Catalog(args.catalog)
    outputs = {split: args.output / f"{STEM}-{split}.jsonl" for split in QUOTAS}
    args.output.mkdir(parents=True, exist_ok=True)
    if args.excluded_families:
        previously_registered = json.loads(args.excluded_families.read_text())
        if previously_registered["catalog_sha256"] != digest(args.catalog):
            raise ValueError("Family exclusion list belongs to a different catalog")
        excluded = set(previously_registered["families"])
    else:
        excluded = registered_families(outputs)
    exclusion_path = args.output / f"{STEM}-excluded-families.json"
    if exclusion_path.exists():
        raise FileExistsError(exclusion_path)
    write_json(exclusion_path, {"catalog_sha256": digest(args.catalog), "families": sorted(excluded)})
    sets = build(catalog, excluded)
    validate_split_groups(sets, lambda row: (row["group"], row["evidence_key"]))
    if set(sets) != set(QUOTAS) or any(not rows for rows in sets.values()):
        raise ValueError("Catalog coverage is too small for a complete experiment")
    for split, rows in sets.items():
        path = outputs[split]
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        groups = {row["group"] for row in rows}
        manifest = {"id": path.stem, "version": "1.0.0", "split": "train" if split == "training" else split,
                    "source": "multilingual EZ-base catalog and fictional supplier lines", "seed": SEED, "record_count": len(rows), "records": len(rows),
                    "eligible": sum(row["expected"] is not None for row in rows), "groups": len(groups),
                    "families": len(groups), "catalog_version": catalog.version, "catalog_sha256": digest(args.catalog),
                    "sha256": digest(path), "generator_sha256": digest(Path(__file__)),
                    "exclusions_sha256": digest(exclusion_path),
                    "languages": dict(Counter(row["language"] for row in rows)),
                    "formats": dict(Counter(row["format"] for row in rows)),
                    "branches": len({group.split("/")[0] for group in groups})}
        write_json(path.with_suffix(".manifest.json"), manifest)
        print(split, len(rows), len(groups), manifest["branches"], manifest["sha256"])


if __name__ == "__main__":
    main()
