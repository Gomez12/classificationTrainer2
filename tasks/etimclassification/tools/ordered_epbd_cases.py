"""Build a manufacturer-held-out bilingual panel from explicit EPBD evidence."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from random import Random
import re

from runtime.decisions import compact
from tools.ordered_breadth_panels import normalized, typed
from tools.prepare_cases import ARTIFACTS, write_rows
from tools.retrieval_session import checked_rows, checksum, read_json, save_json


BOARD = re.compile(r"\b(?:isolatiepla(?:at|ten)|bouwpla(?:at|ten)|pla(?:at|ten)|panneaux?|boards?|slabs?)\b", re.I)
THERMAL_CATEGORIES = {
    "Geëxpandeerd polystyreen": "EV022017",
    "Geëxtrudeerd polystyreen": "EV012633",
    "Cellulair glas": "EV012635",
    "Houtvezel": "EV015258",
    "Houtwol": "EV024021",
}


def load_ventilation(spec):
    if checksum(spec["path"]) != spec["sha256"]:
        raise ValueError("Manufacturer evidence registry changed")
    with open(spec["path"], encoding="utf-8", newline="") as stream:
        return [(r, re.compile(r["title"], re.I)) for r in csv.DictReader(stream, delimiter="\t")]


def board_features(text, category):
    facts = {"EF010216": True}
    sizes = re.search(r"\bDikterange min: ([\d.]+) m \| Dikterange max: ([\d.]+) m", text)
    if sizes and float(sizes[1]) == float(sizes[2]):
        facts["EF000125"] = round(float(sizes[1]) * 1000, 10)
    if material := THERMAL_CATEGORIES.get(category):
        facts["EF002169"] = material
    return facts


def ventilation_features(text):
    motors = set(re.findall(r"\bMotortype \d+: (AC|DC)\b", text))
    return {"EF002735": "EV000460" if motors == {"AC"} else "EV000461"} if len(motors) == 1 else {}


def thermal_split(supplier, seed):
    family = "epbd-building:" + compact(supplier)
    fold = int(sha256(f"{seed}:{family}".encode()).hexdigest()[:8], 16) % 100
    return family, ("confirmation" if fold < 26 else "development" if fold < 42 else "train")


def labelled(rows, rules, catalogs, seed):
    families = defaultdict(dict)
    rng = Random(seed)
    rng.shuffle(rows)
    releases = sorted(catalogs)
    for row in rows:
        sheet = row["source"].rsplit("!", 1)[-1]
        text = row["evidence"]["nl"]
        parts = text.split(" | ")
        if len(parts) < 3 or not row["supplier_id"]:
            continue
        category, title = parts[:2]
        if sheet == "1-1-1" and BOARD.search(title) and category.casefold() not in {"anderen", title.casefold()}:
            code, facts = "EC010879", board_features(text, category)
            family, split = thermal_split(row["supplier_id"], seed)
            rationale = "Explicit prefabricated thermal insulation board and workbook technical fields."
            authority = "EPBD workbook"
        elif sheet == "4-4" and category == "Ventilatiegroep met 2 luchtstromen en met warmteterugwinning":
            match = [r for r, pattern in rules if r["supplier"].casefold() == row["supplier_id"].casefold()
                     and pattern.fullmatch(title)]
            if len(match) != 1:
                continue
            chosen, = match
            code, family, split, authority = (chosen[k] for k in ("class_id", "family", "split", "reference"))
            facts = ventilation_features(text)
            rationale = "Manufacturer documented use and product series match the source heat-recovery declaration."
        else:
            continue
        version = rng.choice([v for v in releases if code in catalogs[v]["Class"]])
        catalog = catalogs[version]
        cls = catalog["Class"][code]
        features = {feature: value for feature, value in facts.items() if typed(catalog, cls, feature, value)}
        parties = families[split].setdefault(family, {})
        parties.setdefault(row["group_id"], {**row, "class_id": code, "version": version, "catalog_group": cls["group"],
                                              "features_expected": features, "proof": rationale,
                                              "authority": authority, "parent_group": family})
    return families


def pairs(split, families, cap, seed):
    rng = Random(seed)
    buckets = {}
    for family, groups in families.items():
        rows = list(groups.values())
        rng.shuffle(rows)
        same_class = {row["class_id"] for row in rows}
        if len(same_class) != 1:
            raise ValueError("Unexpected mixed product role in a language cohort")
        buckets[family] = rows[:cap]
    for rows in buckets.values():
        for row in rows:
            version = row["version"]
            full_text = row["evidence"]
            core = normalized(row, version, split)
            for locale in ("fr", "nl"):
                yield {**core, "locale": locale, "evidence": full_text[locale][:720],
                       "id": f'{core["id"]}:{locale}'}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("config")
    cfg = read_json(cli.parse_args().config)
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    outcomes = labelled(checked_rows(cfg["source"]), load_ventilation(cfg["evidence"]), catalogs, cfg["seed"])
    report = {}
    seen = set()
    for split in ("train", "development", "confirmation"):
        families = outcomes.get(split, {})
        if seen & families.keys():
            raise ValueError("Related product lines cross bilingual splits")
        seen.update(families)
        products = list(pairs(split, families, cfg["cap_per_family"], cfg["seed"]))
        path = f'{cfg["id"]}-{split}.jsonl'
        write_rows(path, products)
        review = {"path": path, "sha256": checksum(ARTIFACTS / path), "pairs": len(products) // 2,
                  "native_groups": len({r["group_id"] for r in products}), "held_families": len(families),
                  "by_class": dict(Counter(r["class_id"] for r in products if r["locale"] == "nl")),
                  "by_release": dict(Counter(r["version"] for r in products if r["locale"] == "nl")),
                  "features": sum(len(r["features_expected"]) for r in products if r["locale"] == "nl")}
        report[split] = review
        print(split, review, flush=True)
    save_json(ARTIFACTS / f'{cfg["id"]}.json', report)


if __name__ == "__main__":
    main()
