"""Generate disjoint supplier-shaped examples for complete sets and order quantities."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from catalog_breadth_data import Catalog, LANGUAGES, paraphrase, registered_families
from framework.datasets.registry import validate_split_groups
from framework.methodology.state import digest, read_json, write_json
from role_retrieval import words


STEM = "catalog-supplied-roles-v1"
QUOTAS = {"development": 2, "confirmation": 3}
SEED = 2026112040
SET_WORDS = {"set", "assortment"}
NON_ARTICLE = {"accessories", "accessory", "repair", "spare", "replacement", "match"}
CONTENT = {
    "nl-NL": ("Set", "ja", "nee", "Uitvoering", "Inhoud levering", "Bestelhoeveelheid",
              "set van 2 volledige artikelen als één levering", "per stuk geleverd",
              "Bronbestanden spreken elkaar tegen. De geleverde uitvoering is onbekend.",
              "Afgebeelde set mag niet als bewijs worden gebruikt."),
    "en": ("Set", "yes", "no", "Variant", "Delivery contents", "Quantity ordered",
           "set of 2 complete items supplied together", "each article sold individually",
           "The exports conflict. The supplied article is unknown.",
           "An illustrated set does not establish what was supplied."),
    "fr": ("Set", "oui", "non", "Variante", "Contenu livré", "Quantité commandée",
           "jeu de deux articles complets livrés ensemble", "article vendu à l'unité",
           "Les exports se contredisent. L'article livré est indéterminé.",
           "Le jeu illustré ne prouve pas le contenu de la livraison."),
    "de": ("Satz", "ja", "nein", "Ausführung", "Lieferumfang", "Bestellmenge",
           "Satz aus zwei vollständigen Artikeln in einer Lieferung", "Artikel wird einzeln geliefert",
           "Die Exporte widersprechen einander. Der gelieferte Artikel ist unbekannt.",
           "Der abgebildete Satz belegt die Lieferung nicht."),
}


def parent(path):
    return path.rsplit("/", 1)[0]


def pair_catalog(catalog, excluded):
    unique = Counter((locale, tuple(words(label))) for leaf in catalog.leaves
                     for locale, label in catalog.nodes[leaf].items() if locale in LANGUAGES)
    singles, packs = defaultdict(list), []
    for leaf in sorted(catalog.leaves):
        label = catalog.nodes[leaf].get("en", "")
        base, _, qualifier = label.partition(",")
        key = tuple(words(base))
        if (not key or len(base) < 5 or NON_ARTICLE.intersection(words(label))
                or parent(leaf) in excluded or unique["en", tuple(words(label))] != 1):
            continue
        if len(key) > 1 and key[-1] in SET_WORDS:
            packs.append((leaf, key[:-1], len(qualifier)))
        elif not SET_WORDS.intersection(key):
            singles[key].append((leaf, len(qualifier)))

    used = set(excluded)
    by_branch = defaultdict(list)
    for pack, role, _ in sorted(packs, key=lambda item: (item[2], item[0])):
        if parent(pack) in used:
            continue
        options = [
            (single, size) for single, size in singles[role]
            if parent(single) not in used and single.split("/")[:2] == pack.split("/")[:2]
        ]
        options.sort(key=lambda item: (parent(item[0]) != parent(pack), item[1], item[0]))
        if not options:
            continue
        single = options[0][0]
        available = tuple(locale for locale in LANGUAGES if all(
            (label := catalog.nodes[leaf].get(locale))
            and unique[locale, tuple(words(label))] == 1 for leaf in (pack, single)
        ))
        if not available:
            continue
        used.update((parent(pack), parent(single)))
        by_branch[pack.split("/")[0]].append((pack, single, available))
    return by_branch


def article(catalog, split, number, pair, locale, kind, rng):
    pack, single, _ = pair
    single_title, _, single_variant = catalog.nodes[single][locale].partition(",")
    _, _, pack_variant = catalog.nodes[pack][locale].partition(",")
    name = paraphrase(single_title.strip(), locale)
    set_key, yes, no, variant_key, supplied_key, quantity_key, bundle, sold_each, uncertain, picture = CONTENT[locale]
    if kind == "pack":
        variant = paraphrase(pack_variant.strip(), locale)
        text = f"{name}, {bundle}"
        fields = {set_key: yes, supplied_key: f"{bundle}. {name}."}
        expected = pack
        rationale = "The order describes a complete set rather than an order quantity of individually sold articles."
    elif kind == "single":
        variant = paraphrase(single_variant.strip(), locale)
        text = f"{name}, {sold_each}"
        fields = {set_key: no, supplied_key: sold_each, quantity_key: f"{rng.randint(2, 9)} PCE"}
        expected = single
        rationale = "The order count is separate from the explicitly stated single-article sales unit."
    else:
        variant = ""
        text = f"{name}. {uncertain}"
        fields = {supplied_key: picture, quantity_key: f"{rng.randint(2, 9)} PCE"}
        expected = None
        rationale = "The source cannot establish whether the illustration depicts the article sold."
    if variant:
        text = f"{text}, {variant}"
        fields[variant_key] = variant
    rid = f"SYN-SOLD-ROLES-V1-{split.upper()}-{number:04}"
    evidence_key = sha256(
        json.dumps((name, text, fields), ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    group = parent(pack)
    return {
        "id": rid, "group": group, "catalog_family": parent(expected) if expected else group,
        "catalog_families": sorted({parent(pack), parent(single)}), "segment": catalog.nodes[group.split("/")[0]]["nl-NL"],
        "format": rng.choice(("json", "xml", "xlsx") if locale == "nl-NL" else ("json", "xml")),
        "language": locale, "source_profile": "supplier-sold-role-vs-order-quantity", "expected": expected,
        "label_status": "synthetic", "evidence_case": kind, "evidence_key": evidence_key,
        "input": {"ProductId": rid, "Language": locale, "name": name, "description": text, "attributes": fields},
        "rationale": rationale,
    }


def build(catalog, excluded):
    rng = Random(SEED)
    splits = {split: [] for split in QUOTAS}
    locale_counts = {split: Counter() for split in QUOTAS}
    for _, pairs in sorted(pair_catalog(catalog, excluded).items()):
        rng.shuffle(pairs)
        for slot in range(max(QUOTAS.values())):
            for split, quota in QUOTAS.items():
                if slot >= quota or not pairs:
                    continue
                pair = pairs.pop()
                locale = min(pair[2], key=lambda value: (locale_counts[split][value], LANGUAGES.index(value)))
                locale_counts[split][locale] += 1
                records = splits[split]
                kinds = ("pack", "single", "ambiguous") if len(records) % 5 == 0 else ("pack", "single")
                for kind in kinds:
                    records.append(article(catalog, split, len(records) + 1, pair, locale, kind, rng))
    validate_split_groups(splits, lambda row: (row["group"], row["evidence_key"]))
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--excluded-families", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    outputs = {split: args.output / f"{STEM}-{split}.jsonl" for split in QUOTAS}
    catalog_checksum = digest(args.catalog)
    if args.excluded_families:
        descriptor = read_json(args.excluded_families)
        if descriptor["catalog_sha256"] != catalog_checksum:
            raise ValueError("Exclusion list belongs to a different catalog")
        excluded = set(descriptor["families"])
    else:
        excluded = registered_families(outputs)
    exclusion = args.output / f"{STEM}-excluded-families.json"
    if any(path.exists() for path in (*outputs.values(), exclusion)):
        raise FileExistsError("Refusing to replace a frozen corpus")
    write_json(exclusion, {"catalog_sha256": catalog_checksum, "families": sorted(excluded)})
    catalog = Catalog(args.catalog)
    splits = build(catalog, excluded)
    for split, path in outputs.items():
        rows = splits[split]
        groups = {row["group"] for row in rows}
        if not groups:
            raise ValueError(f"No new complete-set contrasts available for {split}")
        with path.open("x", encoding="utf-8") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest = {
            "id": path.stem, "version": "1.0.0", "split": split, "seed": SEED, "record_count": len(rows),
            "records": len(rows), "eligible": sum(row["expected"] is not None for row in rows),
            "groups": len(groups), "families": len({family for row in rows for family in row["catalog_families"]}),
            "branches": len({value.split("/")[0] for value in groups}),
            "source": "Official catalog role contrasts and fictional supplier quantities.",
            "catalog_version": catalog.version, "catalog_sha256": catalog_checksum, "sha256": digest(path),
            "generator_sha256": digest(Path(__file__)), "exclusions_sha256": digest(exclusion),
            "formats": dict(Counter(row["format"] for row in rows)),
            "languages": dict(Counter(row["language"] for row in rows)),
        }
        write_json(path.with_suffix(".manifest.json"), manifest)
        print(split, len(rows), len(groups), manifest["branches"], manifest["sha256"])


if __name__ == "__main__":
    main()
