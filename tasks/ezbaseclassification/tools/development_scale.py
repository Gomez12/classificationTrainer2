"""Freeze scaled development data from reserved source groups and separate catalog families."""

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

from fit import training_schedule
from framework.methodology.state import ROOT, digest, read_json, write_json
from scale import CATALOG, LOCALES, TRAINING_MANIFEST, read_golden
from teacher import FOLDER, PROGRESS, RELEASE, SOURCE_TASK, TASK

COUNT = 25_000
SEED = "ezbaseclassification-development-25k-v1"
TARGET = TASK / "datasets/checkdata/goldensynthetic"
NATIVE = FOLDER / "dirty-development-25000.jsonl.gz"
RESERVE = FOLDER / "dirty-confirmation-reserve.jsonl.gz"
SYNTHETIC = FOLDER / "catalog-development-25000.jsonl.gz"
NATIVE_MANIFEST = TASK / "datasets/checkdata/dirty-development-25000.manifest.json"
SYNTHETIC_MANIFEST = TARGET / "catalog-development-25000.manifest.json"


def priority(key):
    return sha256(f"{SEED}|{key}".encode()).digest()


def persist(path, rows):
    payload = sha256()
    count = 0
    with path.open("xb") as output:
        with gzip.GzipFile(filename="", fileobj=output, mode="wb", compresslevel=2, mtime=0) as archive:
            for row in rows:
                record = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                archive.write(record)
                payload.update(record)
                count += 1
    return {"path": path.relative_to(ROOT).as_posix(), "records": count, "sha256": digest(path),
            "payload_sha256": payload.hexdigest()}


def native_panel(progress):
    history = SOURCE_TASK / "datasets/source-pools"
    manifests = [history / f"dirty-group-pools-v{version}.manifest.json" for version in (1, 2, 3)]
    groups = set()
    pools = {}
    rows = []
    for path in manifests:
        pool = read_json(path)
        holds = pool["pools"]["evaluation_holdout"]
        archive = (ROOT / pool["storage"] / holds["path"]).resolve()
        if not archive.is_relative_to(ROOT / ".artifacts/source-pools") or digest(archive) != holds["sha256"]:
            raise ValueError("A fingerprinted reserved supplier pool changed")
        for source, source_meta in pool["source_inventory"].items():
            if progress["input_fingerprints"][f"DirtyInputData/{source}"] != source_meta["sha256"]:
                raise ValueError("The reserved group pool belongs to a different input snapshot")
        count = 0
        with gzip.open(archive, "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["group_key"] in groups or row["label_status"] != "unreviewed":
                    raise ValueError("The reserved group inventory is inconsistent")
                groups.add(row["group_key"])
                rows.append(row)
                count += 1
        if count != holds["groups"]:
            raise ValueError("An incomplete reserved supplier pool was detected")
        pools[pool["id"]] = {"manifest_sha256": digest(path), "archive_sha256": holds["sha256"], "groups": count}
    ordered = sorted(rows, key=lambda row: priority(row["group_key"]))
    first_in_source = {}
    for row in ordered:
        first_in_source.setdefault(row["source_file"], row["group_key"])
    keep = set(first_in_source.values())
    base = [row for row in ordered if row["group_key"] in keep]
    remaining = [row for row in ordered if row["group_key"] not in keep]
    selected = base + remaining[:COUNT - len(base)]
    reserved = remaining[COUNT - len(base):]
    if len(selected) != COUNT or len(selected) + len(reserved) != len(groups):
        raise ValueError("The registered pools cannot supply the complete development set")
    report = {
        "id": "dirty-development-25000-v1", "version": "1", "split": "development", "seed": SEED,
        **persist(NATIVE, selected), "confirmation_reserve": persist(RESERVE, reserved),
        "sources": Counter(row["source_file"] for row in selected),
        "languages": Counter(row["article"]["language"] for row in selected),
        "group_overlap": 0, "protected_pool_origins": pools, "verified_labels": 0,
        "notes": ["Rows remain unreviewed. The pool measures scale and supports independent Teacher labeling.",
                  "Previous-task reserved pools are reused by exact source fingerprint. Earlier review of some groups is possible.",
                  "The 36-article WD-40 source has no group in these reserved archives."],
    }
    write_json(NATIVE_MANIFEST, report)
    return report


TEMPLATES = {
    "nl-NL": ("Leveringsregel", "Omschrijving artikel", "Toepassingsgroep"),
    "fr": ("Désignation article", "Produit vendu", "Groupe de produits"),
    "en": ("Item title", "Product supplied", "Product group"),
    "de": ("Artikeltext", "Lieferposition", "Warengruppe"),
}


def synthetic_panel(progress):
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(CATALOG)
    cases = read_golden(catalog)
    plan = read_json(TASK / f"experiments/configs/{progress['session']}-02-fit.json")
    training = read_json(TRAINING_MANIFEST)
    small_panels = {row["group"] for row in cases}
    scheduled = training_schedule(training, plan["steps"], plan["seed"], small_panels)
    fit_families = {row["family"] for row in scheduled}
    excluded = small_panels | fit_families
    competing_titles = {text.casefold() for leaf in catalog.leaves if leaf.rsplit("/", 1)[0] in excluded
                        for text in catalog.nodes[leaf].values()}
    family_leaves = defaultdict(list)
    for leaf in catalog.leaves:
        family = leaf.rsplit("/", 1)[0]
        if family not in excluded and all(text.casefold() not in competing_titles for text in catalog.nodes[leaf].values()):
            family_leaves[family].append(leaf)
    branches = defaultdict(list)
    for family in family_leaves:
        branches[family.split("/")[0]].append(family)
    panels = set()
    for families in branches.values():
        families.sort(key=priority)
        panels.update(families[:max(1, round(len(families) * 0.4))])
    pool = sorted((leaf for key in panels for leaf in family_leaves[key]), key=priority)
    signatures = Counter((locale, catalog.nodes[leaf][locale].casefold(),
                          catalog.nodes[leaf.rsplit("/", 1)[0]][locale].casefold())
                         for leaf in catalog.leaves for locale in LOCALES)
    selected = []
    seen = set()
    for offset in range(len(LOCALES)):
        for index, leaf in enumerate(pool):
            family = leaf.rsplit("/", 1)[0]
            locale = LOCALES[(index + offset) % len(LOCALES)]
            title = catalog.nodes[leaf][locale]
            group = catalog.nodes[family][locale]
            if signatures[locale, title.casefold(), group.casefold()] != 1:
                continue
            names = TEMPLATES[locale]
            evidence = f"{names[(index + offset) % 2]}: {title} | {names[2]}: {group}"
            if evidence in seen:
                continue
            seen.add(evidence)
            selected.append({"id": f"DEV25K-{len(selected)+1:05}", "language": locale,
                             "expected": leaf, "group": family, "evidence": evidence})
            if len(selected) == COUNT:
                break
        if len(selected) == COUNT:
            break
    if len(selected) != COUNT:
        raise ValueError("The reserved catalog families did not provide 25,000 unique development cases")
    families = {row["group"] for row in selected}
    if families & excluded:
        raise ValueError("A development family overlaps the original panels or fit schedule")
    report = {
        "id": "catalog-development-25000-v1", "version": "1", "split": "development", "seed": SEED,
        **persist(SYNTHETIC, selected), "catalog_sha256": digest(CATALOG),
        "families": len(families), "leaves": len({row["expected"] for row in selected}),
        "branches": len({family.split("/")[0] for family in families}),
        "languages": Counter(row["language"] for row in selected),
        "excluded_fit_schedule_families": len(fit_families),
        "reserved_families": sorted(families), "whole_fit_overlap": 0, "measured_predictions": 0,
        "notes": ["Catalog-caption inputs have authoritative exact labels and supply the scaled structural development benchmark.",
                  "They provide a different signal from independently authored natural-language Golden Synthetic examples.",
                  "Exclude these reserved families and equivalent captions from the next training pool before fitting. "
                  "They were screened against every planned group of the current fit."],
    }
    write_json(SYNTHETIC_MANIFEST, report)
    return report


def main():
    progress = read_json(PROGRESS)
    native = native_panel(progress)
    synthetic = synthetic_panel(progress)
    print(f"Native development {native['records']:,}. Native reserve {native['confirmation_reserve']['records']:,}.")
    print(f"Labeled catalog development {synthetic['records']:,}, across {synthetic['families']:,} reserved families.")


if __name__ == "__main__":
    main()
