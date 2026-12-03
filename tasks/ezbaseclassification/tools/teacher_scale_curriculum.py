"""Generate a multilingual catalog-grounded curriculum in bounded, auditable shards."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from breadth_datasets import LOCALES, WORDS
from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_wide_breadth_dataset import balanced
from teacher_wide_numeric import Catalog
from training_evidence_identity import training_evidence_key


LAYOUTS = (
    ("webshop-xml", "Name", "Description"),
    ("supplier-tsv", "ArticleName", "SpecificationHeader"),
    ("supplier-xlsx", "Product name", "Description"),
    ("bmecat", "Name", "Description"),
    ("datanorm", "Article text", "Long text"),
    ("supplier-zip-tsv", "ArticleName", "Description"),
    ("legacy-webshop-xml", "Name", "Specification 1"),
    ("webshop-zip-xml", "Name", "Description"),
    ("flat-json", "Name", "Description"),
)

# Supplier comments provide ordering context. They never invent product
# measurements, compatibility, certifications or an unobserved variant.
NOTES = {
    "nl-NL": ("De bestelregel geldt voor dit exemplaar.", "Deze regel omschrijft het geleverde product.",
              "De overige gegevens beschrijven het assortiment.", "Controleer de uitvoering bij bestelling.",
              "De algemene reeksgegevens zijn informatief.", "Zie de artikelomschrijving voor de uitvoering.",
              "De bestelvariant staat in de productspecificatie.", "Alleen de genoemde uitvoering wordt geleverd.",
              "De optievelden zijn informatief.", "Het assortiment kan andere uitvoeringen bevatten."),
    "fr": ("Cette ligne concerne l’article fourni.", "La fiche décrit la fourniture de cette commande.",
           "Les autres champs décrivent l’assortiment.", "Vérifier la version sur la ligne de commande.",
           "Les données de gamme sont indicatives.", "La désignation précise la version livrée.",
           "La version commandée figure dans la fiche article.", "Seule la version indiquée est fournie.",
           "Les champs d’options sont indicatifs.", "La gamme peut comprendre d’autres versions."),
    "en": ("The order line identifies this item.", "This line describes the supplied product.",
           "Other fields describe the assortment.", "Check the version on the purchase line.",
           "Range information is provided for reference.", "The item specification identifies the version.",
           "The order specification identifies the supplied variant.", "Only the stated version is supplied.",
           "The option fields are provided for reference.", "Other versions may occur in the product range."),
    "de": ("Diese Bestellposition bezeichnet den gelieferten Artikel.", "Diese Zeile beschreibt den Lieferartikel.",
           "Weitere Felder beschreiben das Sortiment.", "Die Ausführung steht in der Bestellposition.",
           "Sortimentsangaben dienen zur Information.", "Die Artikelbeschreibung benennt die Ausführung.",
           "Die bestellte Variante steht in der Artikelspezifikation.", "Geliefert wird nur die genannte Ausführung.",
           "Optionsfelder dienen zur Information.", "Das Sortiment kann weitere Ausführungen enthalten."),
}


def stable_key(seed, value):
    return sha256(f"{seed}|{value}".encode()).digest()


def catalog_units(catalog, allowed):
    signatures = defaultdict(set)
    captions = {}
    for path in sorted(catalog.leaves):
        labels = {locale: tuple(catalog.labels(path, locale)) for locale in LOCALES}
        captions[path] = labels
        for locale, signature in labels.items():
            signatures[locale, signature].add(path)
    units = defaultdict(list)
    for path in allowed:
        family = path.rsplit("/", 1)[0]
        labels = captions[path]
        for locale, signature in labels.items():
            if not all(signature):
                continue
            other = None
            rivals = signatures[locale, signature]
            if len(rivals) > 1:
                other = next((language for language in LOCALES if language != locale
                              and rivals.intersection(signatures[language, labels[language]]) == {path}), None)
                if other is None:
                    continue
            units[family].append((path, locale, signature, labels.get(other), other))
    return units


def exact_evidence(unit, sibling, variant, shape):
    _, locale, (department, section, family, item), other, other_locale = unit
    _, title_key, body_key = shape
    delivered, version, group, purpose, _, _, _, _, excluded = WORDS[locale]
    note = NOTES[locale][variant // 9 % len(NOTES[locale])]
    subject, comma, qualifier = item.partition(", ")
    # The selected item stays explicit, including when order or reference fields
    # disagree. The localized catalog wording supplies genuine qualifiers only.
    mode = variant % 9
    context = f"{department} / {section} / {family}"
    choice = f"{delivered}: {item}"
    assortment = f"{group}: {context}"
    if mode == 0:
        parts = [f"{title_key}: {item}", f"{body_key}: {note}", assortment]
    elif mode == 1:
        parts = [f"{title_key}: {family}", choice, f"{body_key}: {note}", assortment]
    elif mode == 2:
        parts = [f"{title_key}: {subject}", f"{body_key}: {choice}. {note}", assortment]
    elif mode == 3:
        parts = [f"{title_key}: {item}", f"{body_key}: {note}", assortment, f"{version}: {qualifier if comma else item}"]
    elif mode == 4:
        parts = [assortment, f"{title_key}: {section}", f"{body_key}: {note}", choice]
    elif mode == 5:
        parts = [f"{title_key}: {item}", f"{body_key}: {note}", assortment,
                 *([f"{excluded}: {sibling}"] if sibling else [])]
    elif mode == 6:
        parts = [f"{title_key}: {sibling or family}", f"{body_key}: {note}", choice,
                 *([f"{excluded}: {sibling}"] if sibling else []), assortment]
    elif mode == 7:
        parts = [f"{title_key}: {item.upper()}", f"{body_key}: {note}", f"{purpose}: {family}", assortment]
    else:
        parts = [f"{title_key}: {family}", f"{body_key}: {note}", choice, assortment, f"{version}: {qualifier if comma else item}"]
    if other:
        parts.append(f"{delivered} ({other_locale}): {' / '.join(other)}")
    return " | ".join(parts)


def review_evidence(left, right, variant, shape):
    _, locale, (department, section, family, first), _, _ = left
    second = right[2][-1]
    if variant % 2:
        first, second = second, first
    _, title_key, body_key = shape
    _, _, group, _, _, _, name, description, _ = WORDS[locale]
    parts = [f"{title_key}: {name}", f"{body_key}: {description}",
             f"{group}: {department} / {section} / {family}", f"Variant A: {first}", f"Variant B: {second}"]
    positions = (0, 2, len(parts))
    parts.insert(positions[variant // 2 % len(positions)], f"Order comment: {NOTES[locale][(2, 3, 4, 5, 8, 9)[variant // 6 % 6]]}")
    return " | ".join(parts)


def exact_candidates(units, families):
    by_family = {}
    for family in families:
        # Visit every distinct leaf once before increasing locale multiplicity.
        by_leaf = defaultdict(list)
        for unit in units[family]:
            by_leaf[unit[0]].append(unit)
        ordered = []
        for path, variants in by_leaf.items():
            offset = int.from_bytes(stable_key(0, path)[:2]) % len(variants)
            ordered.append(variants[offset:] + variants[:offset])
        by_family[family] = [items[index] for index in range(max(map(len, ordered)))
                             for items in ordered if index < len(items)]
    frontier = max(map(len, by_family.values()))
    ordered_units = [by_family[family][index] for index in range(frontier)
                     for family in families if index < len(by_family[family])]
    peers = {(family, unit[1], unit[0]): next(
        (other[2][-1] for other in by_family[family] if other[1] == unit[1] and other[0] != unit[0]
         and other[2][-1] != unit[2][-1]), None)
        for family in families for unit in by_family[family]}
    for variant in range(720):
        for index, unit in enumerate(ordered_units):
            family = unit[0].rsplit("/", 1)[0]
            shape = LAYOUTS[(index + variant // 3) % len(LAYOUTS)]
            rendered_variant = variant + index % 9
            yield {"family": family, "source_leaf": unit[0], "expected": unit[0], "possible_leaves": [],
                   "language": unit[1], "format": shape[0], "kind": ("excluded_reference" if rendered_variant % 9 in (5, 6)
                   and peers[family, unit[1], unit[0]] else "sold_item"),
                   "evidence": exact_evidence(unit, peers[family, unit[1], unit[0]], rendered_variant, shape)}


def review_candidates(units, families, seed):
    pairs = []
    for family in families:
        grouped = defaultdict(list)
        for unit in units[family]:
            if unit[3] is None:
                grouped[unit[1]].append(unit)
        for group in grouped.values():
            ordered = sorted(group, key=lambda unit: stable_key(seed, unit[0]))
            matched = list(zip(ordered, ordered[1:]))
            distinct = [(left, right) for left, right in matched if left[2][-1] != right[2][-1]]
            pairs.extend((family, left, right) for left, right in distinct[:4])
    for variant in range(120):
        for index, (family, left, right) in enumerate(pairs):
            shape = LAYOUTS[(index + variant // 3) % len(LAYOUTS)]
            yield {"family": family, "source_leaf": left[0], "expected": None,
                   "possible_leaves":[left[0], right[0]], "language":left[1], "format":shape[0],
                   "kind":"review_unselected_variant", "evidence":review_evidence(left, right, variant, shape)}


def save_shard(folder, number, rows):
    path = folder / f"training-{number:04d}.jsonl.gz"
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as binary:
        with gzip.GzipFile(filename="", fileobj=binary, mode="wb", compresslevel=3, mtime=0) as archive:
            archive.write("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                                  for row in rows).encode("utf-8"))
    temporary.replace(path)
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path), "records": len(rows),
            "exact": sum(bool(row["expected"]) for row in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, sha in config["inputs"].items():
        if digest(ROOT / path) != sha:
            raise ValueError(f"Curriculum input changed: {path}")
    start = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    plan = read_json(ROOT / config["split_plan"])
    training = set(plan["training_families"])
    blocked = set(plan["blocked_leaves"])
    allowed = sorted(path for path in catalog.leaves if path.rsplit("/", 1)[0] in training and path not in blocked)
    units = catalog_units(catalog, allowed)
    families = list(balanced(units, config["seed"]))
    streams = {"exact":exact_candidates(units, families), "review":review_candidates(units, families, config["seed"])}
    target = {"exact":config["exact"], "review":config["review"]}
    folder = ROOT / config["directory"]
    keys, leaves, groups, descriptors = set(), set(), set(), []
    counts, languages, formats, kinds, branches = (Counter() for _ in range(5))
    rows = []
    id_prefix = config["record_prefix"]
    output = folder / "training-manifest.json"
    folder.mkdir(parents=True, exist_ok=True)
    if output.exists() or any(folder.glob("training-*.jsonl.gz")):
        raise FileExistsError("Use a new curriculum directory for a new deterministic build")

    def checkpoint(complete=False):
        write_json(output, {"id": config["id"], "schema":"ezbase-teacher-scale-training-v1",
                            "split":"train", "training_eligible":True, "complete":complete,
                            "catalog":catalog.version, "catalog_sha256":config["inputs"][config["catalog"]],
                            "records":sum(counts.values()), "exact":counts["exact"], "review_controls":counts["review"],
                            "target":target, "leaves":len(leaves), "families":len(groups),
                            "exact_leaves":sorted(leaves), "family_ids":sorted(groups),
                            "configured_families":len(units), "eligible_catalog_leaves":len(allowed),
                            "languages":languages, "source_layouts":formats, "evidence_kinds":kinds, "branches":branches,
                            "shards":descriptors, "split_plan_sha256":digest(ROOT/config["split_plan"]),
                            "limitations":"Generated catalog-grounded supplier layouts stored as normalized JSONL.",
                            "seconds":perf_counter()-start})

    while counts != target:
        arm = "review" if counts["review"] < target["review"] and (
            counts["exact"] >= target["exact"] or (sum(counts.values()) + 1) % 10 == 0) else "exact"
        for record in streams[arm]:
            key = training_evidence_key(record)
            if key not in keys:
                break
        else:
            raise RuntimeError(f"Insufficient independent {arm} evidence variants")
        keys.add(key)
        number = sum(counts.values()) + 1
        record.update(id=f"{id_prefix}-{number:07d}", origin="synthetic", split="train")
        rows.append(record)
        counts[arm] += 1
        if record["expected"]:
            leaves.add(record["expected"])
        groups.add(record["family"])
        languages[record["language"]] += 1
        formats[record["format"]] += 1
        kinds[record["kind"]] += 1
        branches[record["family"].split("/")[0]] += 1
        if len(rows) >= config["shard_size"]:
            descriptors.append(save_shard(folder, len(descriptors)+1, rows))
            rows = []
            checkpoint()
    if rows:
        descriptors.append(save_shard(folder, len(descriptors)+1, rows))
    checkpoint(complete=True)
    print(f"Saved {sum(counts.values()):,} generated records across {len(groups):,} catalog families", flush=True)


if __name__ == "__main__":
    main()
