"""Generate family-disjoint Golden Synthetic WebshopXML provenance examples."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re

from catalog_article_role_data import excluded_families
from catalog_breadth_data import Catalog, LANGUAGES, ROOT, eligible_groups, paraphrase
from framework.datasets.registry import validate_split_groups
from framework.methodology.state import digest, read_json, write_json


STEM = "catalog-xml-provenance-v1"
SEED = 2026112071
QUOTAS = {"development": 55, "confirmation": 55}
WORD = re.compile(r"[^\W_]+")
CONNECTORS = {"de", "du", "des", "en", "et", "pour", "avec", "sans", "for", "with", "and", "without",
              "van", "met", "voor", "zonder", "für", "mit", "und", "aus", "ohne"}
GENERIC_VARIANTS = {"accessoire", "accessoires", "accessories", "divers", "toebehoren", "zubehör", "others",
                    "unspecified", "miscellaneous", "overig", "normaal", "standard", "standaard"}
LOCALES = {
    "nl-NL": {
        "variant": "Uitvoering",
        "article": "{name}. Verpakking per verkoopeenheid.",
        "assortment": "De seriepagina toont ook {reference}. Controleer de artikelregel voor de geleverde variant.",
        "fixed": "Voor elke voorraadregel van deze serie geldt dezelfde uitvoering {variant}.",
        "group_only": "Leveringsregel in vak B, nieuw in doos",
        "incomplete": "Leveringsregel zonder uitvoering. Artikelkeuze open.",
        "choices": "De serie heeft zowel {primary} als {alternative}. Beide zijn uit voorraad leverbaar.",
    },
    "en": {
        "variant": "Variant",
        "article": "{name}. Packed per sales unit.",
        "assortment": "The range page also shows {reference}. Check the article line for the item supplied.",
        "fixed": "Every stock line in this range uses the same variant {variant}.",
        "group_only": "Stock entry in bay B, boxed",
        "incomplete": "Stock line with no variant. Selection pending.",
        "choices": "The range contains both {primary} and {alternative}. Both are stocked as separate articles.",
    },
    "fr": {
        "variant": "Variante",
        "article": "{name}. Emballage par unité de vente.",
        "assortment": "La page de gamme présente aussi {reference}. Vérifier la ligne article pour la variante livrée.",
        "fixed": "Toutes les références en stock de cette série ont la même variante {variant}.",
        "group_only": "Référence en stock au rayon B, en boîte",
        "incomplete": "Ligne en stock sans variante. Le choix reste ouvert.",
        "choices": "La gamme comprend {primary} et {alternative}. Les deux références se vendent séparément.",
    },
    "de": {
        "variant": "Ausführung",
        "article": "{name}. Verpackt je Verkaufseinheit.",
        "assortment": "Auf der Sortimentsseite steht auch {reference}. Die Lieferausführung steht in der Artikelzeile.",
        "fixed": "Für jede Lagerposition dieser Serie gilt dieselbe Ausführung {variant}.",
        "group_only": "Lagerposition im Fach B, im Karton",
        "incomplete": "Lagerposition ohne Ausführung. Die Auswahl ist offen.",
        "choices": "Die Serie enthält {primary} und {alternative}. Beide Artikel sind separat auf Lager.",
    },
}
RATIONALES = {
    "article_specific": "The article description specifies the sold option; the group documentation describes a separate range option.",
    "group_invariant": "The article has the shared item name and the group explicitly declares the distinguishing trait for every option.",
    "typed_article_variant": "The article name and its separately typed trait uniquely specify the sold catalog leaf.",
    "unselected_variant": "The common article name and the group documentation support multiple separate catalog leaves; no item variant was selected.",
}


def name_variants(label):
    name, comma, suffix = label.partition(",")
    if comma and len(name) >= 5 and suffix.strip().casefold() not in GENERIC_VARIANTS:
        yield name, suffix.strip()
    tokens = list(WORD.finditer(name))
    for token in tokens[1:4]:
        boundary = label[token.end():token.end() + 1]
        if boundary not in {" ", ","} or token.group().casefold() in CONNECTORS or token.group().isdecimal():
            continue
        prefix = label[:token.end()]
        variant = label[token.end():].strip(" ,–-/")
        if len(prefix) >= 8 and len(variant) >= 3 and variant.casefold() not in GENERIC_VARIANTS:
            yield prefix, variant


def pair_options(catalog, entries, locales, rng):
    by_name = {}
    for path, languages in entries:
        for locale in languages:
            label = catalog.nodes[path][locale]
            for name, qualifier in dict(name_variants(label)).items():
                by_name.setdefault((locale, name.casefold()), []).append((path, name, qualifier))
    keys = [key for key in by_name if len(by_name[key]) >= 2]
    if not keys:
        return None
    locale = min({key[0] for key in keys}, key=lambda key: (locales[key], LANGUAGES.index(key)))
    choices = rng.choice([by_name[key] for key in keys if key[0] == locale])
    first, second = rng.sample(choices, 2)
    if first[2].casefold() == second[2].casefold():
        return None
    return locale, first, second


def examples(catalog, split, ordinal, family, choice):
    locale, first, alternative = choice
    leaf, base, qualifier = first
    source = LOCALES[locale]
    branch = family.split("/", 1)[0]
    full = paraphrase(catalog.nodes[leaf][locale], locale)
    other = paraphrase(catalog.nodes[alternative[0]][locale], locale)
    base = paraphrase(base, locale)
    qualifier = paraphrase(qualifier, locale)
    assort = source["assortment"].format(reference=other)
    cases = [
        ("article_specific", leaf, source["article"].format(name=full), assort, {}),
        ("typed_article_variant", leaf, source["article"].format(name=base), assort,
         {source["variant"]: qualifier}),
    ]
    if ordinal % 3 == 0:
        cases.append(("unselected_variant", None, source["incomplete"],
                      source["choices"].format(primary=full, alternative=other), {}))
    elif ordinal % 3 == 1:
        cases.append(("group_invariant", leaf, source["group_only"], source["fixed"].format(variant=qualifier), {}))
    for index, (case, expected, description, specification, attributes) in enumerate(cases, 1):
        identity = f"SYN-XML-PROVENANCE-{split.upper()}-{ordinal:03}-{index}"
        fields = {"name": base, "description": description, "group_specifications": [specification],
                  "attributes": attributes}
        evidence = json.dumps(fields, sort_keys=True, ensure_ascii=False).encode()
        yield {
            "id": identity, "group": family, "catalog_family": family, "format": "xml", "language": locale,
            "segment": catalog.nodes[branch]["nl-NL"], "source_profile": "numbered-xml-group-and-article",
            "expected": expected, "label_status": "synthetic", "evidence_case": case,
            "evidence_key": sha256(evidence).hexdigest(), "rationale": RATIONALES[case],
            "input": {"ProductId": identity, "Language": locale, **fields},
        }


def produce(catalog, exclusions):
    rng = Random(SEED)
    branches = eligible_groups(catalog, exclusions)
    order = sorted(branches)
    staged = {}
    for branch in order:
        families = sorted(branches[branch])
        rng.shuffle(families)
        staged[branch] = iter(families)
    quotas = Counter()
    locales = {split: Counter() for split in QUOTAS}
    output = {split: [] for split in QUOTAS}
    while any(quotas[split] < target for split, target in QUOTAS.items()):
        assigned = False
        for branch in order:
            for split, target in QUOTAS.items():
                if quotas[split] >= target:
                    continue
                for family in staged[branch]:
                    choice = pair_options(catalog, branches[branch][family], locales[split], rng)
                    if choice:
                        quotas[split] += 1
                        locales[split][choice[0]] += 1
                        output[split].extend(examples(catalog, split, quotas[split], family, choice))
                        assigned = True
                        break
        if not assigned:
            raise ValueError("The pinned catalog cannot satisfy the disjoint family quotas")
    validate_split_groups(output, lambda row: (row["group"], row["evidence_key"]))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exclusions", type=Path)
    args = parser.parse_args()
    catalog = Catalog(args.catalog)
    fingerprint = digest(args.catalog)
    if args.exclusions:
        exclusion_snapshot = read_json(args.exclusions)
        if exclusion_snapshot["catalog_sha256"] != fingerprint:
            raise ValueError("The prior family exclusions belong to another catalog")
        exclusions = set(exclusion_snapshot["families"])
    else:
        exclusions = excluded_families()
    args.output.mkdir(parents=True, exist_ok=True)
    inventory = args.output / f"{STEM}-excluded-families.json"
    write_json(inventory, {"catalog_sha256": fingerprint, "families": sorted(exclusions)})
    for split, rows in produce(catalog, exclusions).items():
        file = args.output / f"{STEM}-{split}.jsonl"
        with file.open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest = {
            "id": file.stem, "version": "1.0.0", "split": split, "seed": SEED,
            "records": len(rows), "record_count": len(rows), "eligible": sum(row["expected"] is not None for row in rows),
            "groups": len({row["group"] for row in rows}), "families": len({row["catalog_family"] for row in rows}),
            "branches": len({row["segment"] for row in rows}), "catalog_version": catalog.version,
            "catalog_sha256": fingerprint, "sha256": digest(file), "excluded_families_sha256": digest(inventory),
            "generator": {"path": Path(__file__).relative_to(ROOT).as_posix(), "sha256": digest(Path(__file__))},
            "origin": "Distinct pinned catalog sibling labels with authored multilingual XML group and article statements.",
            "limitations": "Controlled catalog-grounded product names provide cleaner evidence than native supplier prose.",
            "breakdown": {field: dict(Counter(row[field] for row in rows))
                          for field in ("format", "language", "segment", "evidence_case")},
        }
        write_json(file.with_suffix(".manifest.json"), manifest)
        print(split, manifest["records"], manifest["eligible"], manifest["groups"], manifest["branches"])


if __name__ == "__main__":
    main()
