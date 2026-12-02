"""Combine bilingual workbook product proofs with versioned official language inputs."""

import argparse
from collections import Counter, defaultdict
from random import Random

from runtime.decisions import MultiViewClassSearch, compact, label
from tools.ordered_epbd_cases import labelled, load_ventilation, pairs
from tools.ordered_native_curriculum import decisions
from tools.prepare_cases import ARTIFACTS, balanced, write_rows
from tools.rank_lexicon import load
from tools.retrieval_session import checked_rows, checksum, read_json, save_json


LOCAL_FORMATS = {
    "fr": ("Désignation de l’article : {}. La description indique le produit livré.",
           "{} | Article vendu à l’unité.", "Article de catalogue : {} | Fourniture selon cette désignation."),
    "nl": ("Artikelomschrijving: {}. Dit is het geleverde artikel.",
           "{} | Per stuk leverbaar.", "Catalogusartikel: {} | Levering volgens deze omschrijving."),
}


def catalog_products(catalogs, blocked, limit, seed):
    rng = Random(seed)
    positions = [(version, code, entry) for version, catalog in catalogs.items()
                 for code, entry in catalog["Class"].items() if code not in blocked]
    rng.shuffle(positions)
    unique = {}
    for version, code, entry in positions:
        names = {locale: label(entry, locale) for locale in LOCAL_FORMATS}
        if not all(any(compact(name) == compact(caption) and key.casefold().startswith(locale)
                       for key, caption in entry["labels"].items()) for locale, name in names.items()):
            continue
        if all(compact(name) == compact(entry["labels"].get("EN", "")) for name in names.values()):
            continue
        group_id = f"localized-catalog:{code}"
        unique.setdefault(group_id, {"version": version, "class_id": code, "catalog_group": entry["group"],
                                     "parent_group": group_id, "group_id": group_id, "locale": "fr/nl",
                                     "names": names})
    for row in balanced(unique.values(), limit, 1, seed):
        for locale, alternatives in LOCAL_FORMATS.items():
            group = row["group_id"] + ":" + locale
            evidence = rng.choice(alternatives).format(row["names"][locale])
            yield {**row, "kind": "class", "id": group, "group_id": group, "locale": locale,
                   "source": "Independent localized IXF field synthetic", "split": "train", "evidence": evidence}


def for_training(row, split):
    parent = row["parent_group"]
    return {**row, "parent_group": parent, "group_id": "epbd-lang:" + row["id"],
            "source": f'EPBD native {row["class_id"]}', "split": split}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("config")
    cfg = read_json(cli.parse_args().config)
    rng = Random(cfg["seed"])
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    source = checked_rows(cfg["source"])
    anchors = load_ventilation(cfg["source_evidence"])
    all_families = labelled(source, anchors, catalogs, cfg["native_split_seed"])
    native = list(pairs("train", all_families["train"], cfg["native_cap_per_family"], cfg["native_split_seed"]))
    dev = checked_rows(cfg["native_development"])
    protected = checked_rows(cfg["native_confirmation"])
    for prior in (dev, protected):
        if {r["parent_group"] for r in prior} & {r["parent_group"] for r in native}:
            raise ValueError("A documented supplier family overlaps protected language evaluation")
        if {r["group_id"] for r in prior} & {r["group_id"] for r in native}:
            raise ValueError("A bilingual product overlaps protected language evaluation")
    catalog_rows = list(catalog_products(catalogs, {r["class_id"] for r in protected},
                                         cfg["catalog_groups"], cfg["seed"]))
    displays, _ = load(cfg["lexicon"], catalogs)
    search = MultiViewClassSearch(displays)
    families = defaultdict(list)
    for version, catalog in catalogs.items():
        for code, cls in catalog["Class"].items():
            families[version, cls["group"]].append(code)
    train_base = [for_training(row, "train") for row in native] + catalog_rows
    dev_base = [for_training(row, "development") for row in dev]
    train = list(decisions(train_base, displays, search, families, rng, cfg["negatives"], distinct_local=True))
    development = list(decisions(dev_base, displays, search, families, rng, cfg["negatives"], distinct_local=True))
    old = defaultdict(list)
    for row in checked_rows(cfg["retention"]):
        old[row["group_id"]].append(row)
    retained = rng.sample(list(old), min(len(old), cfg["retention_groups"]))
    train.extend(row for key in retained for row in old[key])
    development.extend(checked_rows(cfg["retention_development"]))
    report = {"native_products": len({r["group_id"] for r in native}), "native_language_examples": len(native),
              "native_manufacturers_and_series": len({r["parent_group"] for r in native}),
              "localized_catalog_groups": len(catalog_rows) // len(LOCAL_FORMATS),
              "catalog_families": len({r["catalog_group"] for r in catalog_rows}),
              "panels": {}}
    for split, rows in (("train", train), ("development", development)):
        filename = f'{cfg["id"]}-{split}.jsonl'
        rng.shuffle(rows)
        write_rows(filename, rows)
        report["panels"][split] = {"path": filename, "sha256": checksum(ARTIFACTS / filename),
                                   "decisions": len(rows), "groups": len({r["group_id"] for r in rows}),
                                   "decisions_by_source": Counter(r["source"] for r in rows)}
    save_json(ARTIFACTS / f'{cfg["id"]}.json', report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
