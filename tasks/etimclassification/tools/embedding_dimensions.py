"""Build independent examples that bind ordered dimensions to ETIM features."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random
import re

from runtime.decisions import feature_options, label
from tools.prepare_cases import ARTIFACTS, balanced, feature_case, supplier_pool, write_rows
from tools.retrieval_session import checked_rows, checksum, read_json, save_json


DIMENSIONS = ("EF000040", "EF000008", "EF000049")
FORMATS = {
    "de": ("H × B × T", "Produktabmessungen", "Versandkarton", "Gehäusemaß in der Reihenfolge Höhe, Breite, Tiefe"),
    "en": ("H × W × D", "Unit dimensions", "Shipping carton", "Housing measurements in height, width, depth order"),
    "nl": ("H × B × D", "Productafmetingen", "Verzenddoos", "Behuizingsmaten in de volgorde hoogte, breedte, diepte"),
    "fr": ("H × l × P", "Dimensions du produit", "Carton d’expédition", "Cotes du boîtier dans l’ordre hauteur, largeur, profondeur"),
}
TRIPLES = re.compile(r"\bH\s*[x×]\s*[BW]\s*[x×]\s*[TD]\s*[)\]:=]*\s*"
                     r"(\d+(?:[.,]\d+)?)\s*[x×]\s*(\d+(?:[.,]\d+)?)\s*[x×]\s*(\d+(?:[.,]\d+)?)",
                     re.IGNORECASE)


def real_draw(config, catalogs):
    occupied = {row["group_id"] for spec in config["exclude"] for row in checked_rows(spec)}
    protected = {row["evidence"] for spec in config["observed_panels"] for row in checked_rows(spec)}
    pool, _ = supplier_pool(catalogs)
    rng = Random(config["seed"])
    rng.shuffle(pool)
    choices = {}
    for row in pool:
        if row["group_id"] in occupied or row["evidence"] in protected or row["group_id"] in choices:
            continue
        match = TRIPLES.search(row["evidence"])
        if not match:
            continue
        expected = dict(zip(DIMENSIONS, (float(x.replace(",", ".")) for x in match.groups()), strict=True))
        verified = {code: value for code, value in expected.items() if row["features"].get(code) == value}
        if len(verified) < 2:
            continue
        catalog = catalogs[row["version"]]
        specs = catalog["Class"][row["class_id"]]["features"]
        offered = {code: value for code, value in verified.items()
                   if value in [x for x, _ in feature_options(
                       catalog, specs[code], "Numeric", row["evidence"], row["locale"])]}
        if len(offered) >= 2:
            choices[row["group_id"]] = {**row, "features_expected": offered}
    rows = balanced(choices.values(), config["draw"], 1, config["seed"])
    name = config["id"] + ".jsonl"
    write_rows(name, rows)
    print("Fresh supplier dimension draw", len(rows), len({r["catalog_group"] for r in rows}),
          sum(len(r["features_expected"]) for r in rows), checksum(ARTIFACTS / name), flush=True)


def available(catalogs, blocked, seed):
    rng = Random(seed)
    candidates = []
    for release, catalog in catalogs.items():
        for code, cls in catalog["Class"].items():
            fields = cls["features"]
            if code in blocked or not all(key in fields and catalog["Feature"][key]["type"] == "Numeric"
                                          and "mm" in catalog["Unit"].get(fields[key]["unit"], {}).get(
                                              "symbols", {}).values() for key in DIMENSIONS):
                continue
            candidates.append({"version": release, "class_id": code, "catalog_group": cls["group"],
                               "group_id": f"dimensions:{code}",
                               "locale": rng.choice(("de", "de", "en", "nl", "fr"))})
    rng.shuffle(candidates)
    unique = {}
    for row in candidates:
        unique.setdefault(row["group_id"], row)
    return list(unique.values())


def examples(rows, catalogs, rng, split):
    for row in rows:
        catalog = catalogs[row["version"]]
        cls = catalog["Class"][row["class_id"]]
        locale = row["locale"]
        dimensions = rng.sample(range(90, 850), 3)
        carton = [size + rng.randrange(10, 40) for size in dimensions]
        while len(set(dimensions + carton)) < 6:
            carton = [size + rng.randrange(10, 40) for size in dimensions]
        order, product_term, carton_term, prose = FORMATS[locale]
        values = " × ".join(map(str, dimensions)) + " mm"
        box = " × ".join(map(str, carton)) + " mm"
        if split == "development":
            evidence = f"{label(cls, locale)} | {carton_term}: {box}. {prose}: {values}."
        else:
            inside = f"{product_term} ({order}): {values}"
            packing = f"{carton_term} ({order}): {box}"
            evidence = " | ".join([label(cls, locale), *(rng.sample([inside, packing], 2))])
        case = {**row, "id": row["group_id"], "source": "Synthetic dimension binding",
                "split": split, "evidence": evidence}
        for feature, expected in zip(DIMENSIONS, dimensions, strict=True):
            options = feature_options(catalog, cls["features"][feature], "Numeric", evidence, locale)
            if expected not in {value for value, _ in options}:
                raise ValueError(f"Dimension {feature} is missing from its generated candidate menu")
            yield feature_case(case, catalog, feature, expected, options, rng)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    rng = Random(config["seed"])
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    if config.get("mode") == "real_draw":
        real_draw(config, catalogs)
        return
    blocked = {row["class_id"] for source in config["exclude"] for row in checked_rows(source)}
    retention = checked_rows(config["retention"])
    used = {row["class_id"] for row in retention}
    pool = available(catalogs, blocked, config["seed"])
    development = balanced((row for row in pool if row["class_id"] not in used),
                           config["development_groups"], 1, config["seed"])
    occupied = {row["group_id"] for row in development}
    training = balanced((row for row in pool if row["group_id"] not in occupied),
                        config["training_groups"], 1, config["seed"])
    decisions = list(examples(training, catalogs, rng, "train"))
    retained = rng.sample(retention, min(len(retention), config["retention_cases"]))
    decisions.extend(retained)
    rng.shuffle(decisions)
    panels = {}
    for name, rows in (("training", decisions), ("development", list(examples(development, catalogs, rng, "development")))):
        path = config["id"] + ("-dev" if name == "development" else "") + ".jsonl"
        write_rows(path, rows)
        panels[name] = {"path": path, "sha256": checksum(ARTIFACTS / path), "decisions": len(rows),
                        "groups": len({row["group_id"] for row in rows}),
                        "families": len({row["catalog_group"] for row in rows}),
                        "locales": dict(Counter(row["locale"] for row in rows)),
                        "versions": dict(Counter(row["version"] for row in rows))}
        print(name, panels[name], flush=True)
    save_json(ARTIFACTS / f'{config["id"]}-summary.json', panels)


if __name__ == "__main__":
    main()
