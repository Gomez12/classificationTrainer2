"""Generate group-disjoint multilingual training and Golden Synthetic evaluation data."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from time import perf_counter
from unicodedata import normalize

from framework.methodology.state import ROOT, digest, read_json, write_json
from scale import read_golden
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, STATE, TASK, update_current

LOCALES = ("nl-NL", "fr", "en", "de")
# Each layout corresponds to a source shape observed in the inventory. The names are
# synthetic fixture identifiers. They do not imply any particular supplier catalog.
FORMS = (
    ("supplier-xlsx", "workbook"),
    ("supplier-tsv", "uncompressed-table"),
    ("supplier-zip-tsv", "archived-table"),
    ("webshop-xml", "workwear-xml"),
    ("webshop-xml", "accessory-xml"),
    ("webshop-xml", "maintenance-xml"),
    ("legacy-xml", "legacy-product-detail"),
    ("webshop-zip-xml", "international-xml"),
    ("flat-json", "generic-product"),
)
WORDS = {
    "nl-NL": ("Geleverd artikel", "Uitvoering", "Groep", "Toepassing", "Prijs per stuk",
              "Alleen de omschreven uitvoering wordt geleverd", "Variant ontbreekt",
              "Het artikel kan elk van de onderstaande uitvoeringen zijn. Welke uitvoering is besteld, is onbekend.",
              "Ter referentie, niet meegeleverd"),
    "fr": ("Article fourni", "Version", "Gamme", "Application", "Vendu à l'unité",
           "Seule la version décrite est fournie", "Version indéterminée",
           "L'article peut être l'une des variantes ci-dessous. La variante commandée est inconnue.",
           "À titre de référence, non fourni"),
    "en": ("Delivered item", "Version", "Range", "Application", "Sold per unit",
           "The described version is the supplied item", "Variant unspecified",
           "The item could be either version below. The ordered variant is missing.",
           "For reference only, not supplied"),
    "de": ("Lieferposition", "Ausführung", "Produktreihe", "Verwendung", "Verkauf pro Stück",
           "Geliefert wird ausschließlich die beschriebene Ausführung", "Ausführung unbekannt",
           "Der Artikel kann eine der unten genannten Ausführungen sein. Die bestellte Ausführung ist unbekannt.",
           "Nur als Referenz, nicht im Lieferumfang"),
}
NAMES = {
    "train": "source-shaped-curriculum-v2",
    "development": "source-shaped-golden-development-v2",
    "confirmation": "source-shaped-golden-confirmation-v2",
}


def folding(value):
    return " ".join(re.findall(r"[^\W_]+", normalize("NFKC", value).casefold()))


def order(seed, key):
    return sha256(f"{seed}|{key}".encode()).digest()


def expand_inventory(catalog, prior_families, prior_training, seed):
    """Assign complete families before selecting variants, excluding caption collisions."""
    headers = defaultdict(set)
    sibling_titles = Counter()
    for leaf in catalog.leaves:
        family = leaf.rsplit("/", 1)[0]
        for locale, label in catalog.nodes[leaf].items():
            headers[folding(label)].add(family)
            sibling_titles[family, locale, folding(label)] += 1
    leaves = defaultdict(list)
    rejected = Counter()
    for leaf in catalog.leaves:
        family = leaf.rsplit("/", 1)[0]
        if family in prior_families:
            rejected["earlier_evaluation_family"] += 1
            continue
        if any(len(headers[folding(label)]) > 1 for label in catalog.nodes[leaf].values()):
            rejected["cross_family_caption_alias"] += 1
            continue
        if any(sibling_titles[family, locale, folding(label)] > 1 for locale, label in catalog.nodes[leaf].items()):
            rejected["repeated_sibling_caption"] += 1
            continue
        leaves[family].append(leaf)
    branches = defaultdict(list)
    for family in leaves:
        if family not in prior_training:
            branches[family.split("/")[0]].append(family)
    assignments = {family: "train" for family in leaves}
    for branch in branches.values():
        branch.sort(key=lambda family: order(seed, family))
        # Preserve one eligible family for training wherever a branch can support all splits.
        confirmation_count = max(1, round(len(branch) * 0.12)) if len(branch) >= 3 else 0
        development_count = max(1, round(len(branch) * 0.23)) if len(branch) >= 2 else 0
        for family in branch[:confirmation_count]:
            assignments[family] = "confirmation"
        for family in branch[confirmation_count:confirmation_count + development_count]:
            assignments[family] = "development"
    return leaves, assignments, rejected


def branch_balanced(leaves, assignments, split, seed):
    families = defaultdict(list)
    for family, partition in assignments.items():
        if partition == split:
            families[family.split("/")[0]].append(family)
    for group in families.values():
        group.sort(key=lambda family: order(seed, family))
    width = max(map(len, families.values()))
    ordered = [group[index] for index in range(width) for group in families.values() if index < len(group)]
    return ordered, [leaf for depth in range(max(len(leaves[f]) for f in ordered)) for f in ordered
                     if depth < len(leaves[f]) for leaf in [leaves[f][depth]]]


def layout(locale, variant, id_number):
    # Include the historically sparse workbook and maintenance shapes even on the first family.
    if locale in {"en", "fr"} and (variant + id_number) % 3:
        return FORMS[7]
    return FORMS[(variant * 7 + id_number) % len(FORMS)]


def make_exact(catalog, leaf, locale, variant, ordinal, neighbor):
    family = leaf.rsplit("/", 1)[0]
    title = catalog.nodes[leaf][locale]
    parent = catalog.nodes[family][locale]
    head, separator, tail = title.partition(", ")
    supplied, version, group, purpose, unit, wording, _, _, excluded = WORDS[locale]
    note = catalog.nodes[neighbor][locale] if neighbor else None
    form, shape = layout(locale, variant, ordinal)
    mode = variant % 12
    maker = f"MX-{(variant * 7 + ordinal) % 19:02}"
    if mode == 0:
        name, description, attributes = title, f"{unit}. {wording}.", {group: parent, "Brand": maker}
    elif mode == 1:
        name, description, attributes = head, f"{supplied}: {title}.", {version: tail if separator else title}
    elif mode == 2:
        name, description, attributes = parent, f"{supplied}: {title}.", {"Specification": wording, "Brand": maker}
    elif mode == 3:
        name, description, attributes = title, f"{group}: {parent}. {unit}.", {"SpecificationHeader": wording}
    elif mode == 4:
        name, description, attributes = parent, wording, {supplied: title, "Type": parent, "Brand": maker}
    elif mode == 5:
        name, description, attributes = title, f"{excluded}: {note}." if note else unit, {purpose: parent}
    elif mode == 6:
        name, description, attributes = head, f"{wording}. {supplied}: {title}.", {"Kind": parent, "Brand": maker}
    elif mode == 7:
        name, description, attributes = catalog.nodes[leaf]["en"], f"{supplied}: {title}.", {group: parent}
    elif mode == 8:
        name, description, attributes = head, f"{wording}. {unit}.", {supplied: title, purpose: parent}
    elif mode == 9:
        name, description, attributes = title.upper(), wording, {version: tail if separator else parent, "Kind": parent}
    elif mode == 10:
        name, description, attributes = parent, f"{unit}. {supplied}: {title}.", {"SpecificationFooter": wording}
    else:
        name, description, attributes = tail if separator else parent, f"{supplied}: {title}.", {
            version: head, "SpecificationHeader": parent, "Brand": maker,
        }
    return {"group": family, "expected": leaf, "language": locale, "format": form, "layout": shape,
            "input": {"name": name, "description": description, "attributes": attributes},
            "kind": "sold_item_with_reference_context" if mode == 5 and note else "catalog_grounded_article",
            "rationale": "An explicit sold-item field retains the unique official caption and its distinguishing variant."}


def make_review(catalog, family, variants, locale, variant, ordinal):
    left, right = variants
    _, _, group, _, _, _, name, description, _ = WORDS[locale]
    form, shape = layout(locale, variant, ordinal)
    return {"group": family, "expected": None, "language": locale, "format": form, "layout": shape,
            "input": {"name": name, "description": description, "attributes": {
                group: catalog.nodes[family][locale],
                "Variant A": catalog.nodes[left][locale], "Variant B": catalog.nodes[right][locale],
            }},
            "possible_leaves": [left, right], "kind": "review_unselected_variant",
            "rationale": "Two different valid level-four outcomes are listed and the ordered variant is unspecified."}


def record_rows(catalog, leaves, assignments, split, count, controls, seed):
    families, ordered = branch_balanced(leaves, assignments, split, seed)
    seen = set()
    known, missing = 0, 0
    for variant in range(64):
        for index, leaf in enumerate(ordered):
            if known == count - controls:
                break
            family = leaf.rsplit("/", 1)[0]
            locale = LOCALES[(variant // 12 + index) % len(LOCALES)]
            peers = leaves[family]
            neighbor = peers[(peers.index(leaf) + 1) % len(peers)] if len(peers) > 1 else None
            row = make_exact(catalog, leaf, locale, variant + index % 12, index, neighbor)
            key = json.dumps(row["input"], sort_keys=True, ensure_ascii=False)
            if key in seen:
                continue
            seen.add(key)
            known += 1
            yield row
        if known == count - controls:
            break
    # A control simulates incomplete export evidence, not a random negative label.
    for variant in range(48):
        for index, family in enumerate(families):
            if missing == controls:
                break
            peers = leaves[family]
            if len(peers) < 2:
                continue
            left = peers[variant % len(peers)]
            right = peers[(variant + 1 + variant // len(peers)) % len(peers)]
            locale = LOCALES[(variant + index) % len(LOCALES)]
            if left == right or folding(catalog.nodes[left][locale]) == folding(catalog.nodes[right][locale]):
                continue
            row = make_review(catalog, family, (left, right), locale, variant, index)
            key = json.dumps(row["input"], sort_keys=True, ensure_ascii=False)
            if key in seen:
                continue
            seen.add(key)
            missing += 1
            yield row
        if missing == controls:
            break
    if known + missing != count:
        raise ValueError(f"{split} supplied {known:,} labeled and {missing:,} review records against a target of {count:,}")


def manifest_path(split):
    folder = "datasets/syntheticdata" if split == "train" else "datasets/checkdata/goldensynthetic"
    return TASK / folder / f"{NAMES[split]}.manifest.json"


def write_split(catalog, rows, split, config, source):
    name = NAMES[split]
    target = FOLDER / f"{name}.jsonl.gz"
    content = sha256()
    counts, languages, layouts, forms = Counter(), Counter(), Counter(), Counter()
    families, exact_leaves, branches = set(), set(), set()
    latest = perf_counter()
    with target.open("xb") as output, gzip.GzipFile(filename="", fileobj=output, compresslevel=2, mtime=0) as stream:
        for row in rows:
            ordinal = counts["records"] + 1
            row.update(id=f"{name}-{ordinal:06}", split=split)
            counts["records"] = ordinal
            if row["expected"]:
                exact_leaves.add(row["expected"])
                counts["exact"] += 1
            else:
                counts["review_controls"] += 1
            families.add(row["group"])
            branches.add(row["group"].split("/")[0])
            languages[row["language"]] += 1
            layouts[row["layout"]] += 1
            forms[row["format"]] += 1
            data = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
            content.update(data)
            stream.write(data)
            if perf_counter() - latest > 15:
                latest = perf_counter()
                update_current(phase=f"Generated {ordinal:,} records in the {split} split")
    manifest = {
        "id": name, "version": "2", "split": split, "path": target.relative_to(ROOT).as_posix(),
        "sha256": digest(target), "payload_sha256": content.hexdigest(), **counts,
        "families": len(families), "branches": len(branches), "leaves": len(exact_leaves),
        "languages": languages, "formats": forms, "source_shapes": layouts,
        "catalog_version": catalog.version, "catalog_sha256": digest(CATALOG),
        "family_ids": sorted(families), "source_profile_sha256": digest(source), "configuration": config["id"],
        "label_provenance": "Unique official multilingual catalog captions and explicit missing-variant controls",
        "limitations": ["Generated catalog-anchored text with independent layout and family holdouts. "
                        "Real product accuracy requires separately verified native outcomes."],
    }
    write_json(manifest_path(split), manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    progress = read_json(PROGRESS)
    source = FOLDER / "breadth-inventory.json"
    if digest(source) != config["source_profile_sha256"] or progress["runs"][-1]["review"]["decision"] != config["prior_decision"]:
        raise ValueError("Use the completed and reviewed input inventory")
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    catalog = Catalog(CATALOG)
    state = read_json(STATE)
    older = TASK / state["datasets"]["catalog_development_25000"]
    if digest(older) != config["prior_catalog_development_sha256"]:
        raise ValueError("The prior protected family set changed")
    prior_families = set(read_json(older)["reserved_families"])
    prior_families.update(row["group"] for row in read_golden(catalog) if row["expected"])
    checkpoint_file = ROOT / config["old_checkpoint"]["path"] / "training.json"
    if digest(checkpoint_file) != config["old_checkpoint"]["files"]["training.json"]:
        raise ValueError("The earlier adapter family ledger changed")
    trained = {row["family"] for row in read_json(checkpoint_file)["events"]}
    leaves, assignments, excluded = expand_inventory(catalog, prior_families, trained, config["seed"])
    results = {}
    for split in ("development", "confirmation", "train"):
        options = config["targets"][split]
        rows = record_rows(catalog, leaves, assignments, split, options["records"], options["controls"], config["seed"])
        results[split] = write_split(catalog, rows, split, config, source)
    for split, item in results.items():
        for another in results.keys() - {split}:
            if set(item["family_ids"]) & set(results[another]["family_ids"]):
                raise ValueError("Related catalog families overlap the dataset splits")
    receipt = FOLDER / "breadth-datasets.json"
    write_json(receipt, {"splits": {split: {"manifest": manifest_path(split).relative_to(TASK).as_posix(),
                                            "sha256": digest(manifest_path(split))} for split in results},
                         "excluded_leaves": excluded, "prior_training_groups": len(trained),
                         "prior_evaluation_groups": len(prior_families), "overlap": 0})
    update_current(breadth_datasets={f"{split} {metric}": item.get(metric, 0) for split, item in results.items()
                                    for metric in ("records", "families", "branches", "review_controls")},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)},
                   phase="Saved three audited, disjoint training and Golden Synthetic datasets", device="cpu")


if __name__ == "__main__":
    main()
