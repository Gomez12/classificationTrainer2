"""Create feature-binding training decisions with realistic numeric competitors."""

import argparse
from collections import Counter
from random import Random
import re

from runtime.decisions import feature_options, label
from tools.compare_search import original_evidence
from tools.prepare_cases import ARTIFACTS, feature_case, write_rows
from tools.retrieval_session import checked_rows, checksum, read_json, save_json


GERMAN_FIELDS = {
    "EF009347": "maximale Systemleistung",
    "EF009349": "Bemessungslichtstrom",
    "EF000035": "Lampenleistung",
    "EF001950": "Nennaufnahmeleistung",
    "EF000346": "Leistungsaufnahme",
    "EF000169": "Nennleistung",
    "EF000008": "Breite",
    "EF000049": "Tiefe",
    "EF000040": "Höhe",
    "EF001438": "Länge",
    "EF000551": "Durchmesser",
    "EF000015": "Außendurchmesser",
    "EF000065": "Innendurchmesser",
    "EF000167": "Eigengewicht",
    "EF001951": "Maschinengewicht",
    "EF001456": "Höhe/Tiefe",
    "EF000213": "Nennspannung",
    "EF000002": "Nennspannung",
    "EF003625": "Anschlussspannung",
    "EF000001": "Nennstrom",
    "EF000047": "Stromaufnahme",
    "EF020449": "maximaler Betriebsdruck",
    "EF000634": "Höchstdruck",
    "EF002226": "maximaler Volumenstrom",
    "EF004983": "maximaler Scheibendurchmesser",
    "EF000176": "Behältervolumen",
    "EF001985": "Akkukapazität",
    "EF023182": "zulässige Dauertemperatur des Mediums",
    "EF005127": "Bemessungsspannung",
}

ITEM_TERMS = {"de": ("Lieferumfang", "nur Zubehör, separat erhältlich"),
              "en": ("Supplied item", "optional accessory, sold separately"),
              "nl": ("Leveringsomvang", "los verkrijgbaar accessoire"),
              "fr": ("Contenu livré", "accessoire vendu séparément")}


def name(catalog, code, locale):
    return GERMAN_FIELDS.get(code, label(catalog["Feature"][code], locale)) if locale == "de" else label(
        catalog["Feature"][code], locale)


def value_for(kind, symbol, rng):
    if symbol.lower() == "lm":
        base = rng.choice([950, 1450, 2500, 3200, 4800])
    elif symbol.lower() in {"kw", "a", "kg"}:
        base = rng.choice([1.5, 3.5, 5.5, 8.0, 9.5])
    elif symbol.lower() in {"v", "mv"}:
        base = rng.choice([12, 24, 36, 48, 110, 230, 400])
    else:
        base = rng.choice([6, 9, 12, 18, 24, 36, 45, 80, 95, 140, 200])
    return [base, base * 2] if kind == "Range" else base


def render(value, unit, locale, terse):
    decimals = "," if locale != "en" else "."
    if isinstance(value, list):
        text = "–".join(format(number, "g").replace(".", decimals) for number in value)
    else:
        text = format(value, "g").replace(".", decimals)
    return text + ("" if terse else " ") + unit


def train_examples(row, catalogs, rng):
    version = row["version"]
    catalog = catalogs[version]
    cls = catalog["Class"][row["class_id"]]
    features = [(code, spec, catalog["Feature"][code]["type"]) for code, spec in cls["features"].items()]
    features = [(code, spec, kind) for code, spec, kind in features
                if code in GERMAN_FIELDS and kind in ("Numeric", "Range") and spec["unit"]]
    rng.shuffle(features)
    for code, spec, kind in features[:3]:
        symbol = next(iter(catalog["Unit"].get(spec["unit"], {}).get("symbols", {}).values()), "")
        if not symbol or symbol in {"-", "1"}:
            continue
        neighbors = [other for other, entry in cls["features"].items()
                     if other != code and entry["unit"] == spec["unit"]
                     and catalog["Feature"][other]["type"] == kind]
        other = rng.choice(neighbors) if neighbors else None
        for locale in ("de", rng.choice(("nl", "en", "fr"))):
            term = name(catalog, code, locale)
            selected = value_for(kind, symbol, rng)
            competitor = value_for(kind, symbol, rng)
            if selected == competitor:
                continue
            title = label(cls, locale)
            inclusion, accessory = ITEM_TERMS[locale]
            if not title or not term:
                continue
            primary = f"{term} {render(selected, symbol, locale, rng.random() < .60)}"
            alternative = f"{accessory}: {term} {render(competitor, symbol, locale, True)}"
            if other:
                alternative = f"{name(catalog, other, locale)}: {render(competitor, symbol, locale, True)}"
            allowed = f"{title} | {inclusion}: {primary}"
            valid = " | ".join((allowed, alternative))
            if rng.random() < .50:
                valid = f"{title} | {alternative} | {inclusion}: {primary}"
            absent = f"{title} | {alternative}"
            original = {**row, "locale": locale, "source": "IXF numeric binding synthetic"}
            for evidence, answer in ((valid, selected), (absent, None)):
                choices = feature_options(catalog, spec, kind, evidence, locale)
                if not choices or (answer is not None and answer not in [value for value, _ in choices]):
                    continue
                yield feature_case({**original, "evidence": evidence}, catalog, code, answer, choices, rng)


def native_features(config, catalogs, rng):
    rules = {
        "makita": [
            (("EF000213", "EF000002"), r"(?:^|\|)\s*volt \(spanning\)\s*:\s*([^|]+)"),
            (("EF001950",), r"(?:^|\|)\s*opgenomen vermogen\s*:\s*([^|]+)"),
            (("EF000174",), r"(?:^|\|)\s*slaglengte\s*:\s*([^|]+)"),
            (("EF002855",), r"(?:^|\|)\s*(?:diameter zaagblad|zaagblad diameter)\s*:\s*([^|]+)"),
        ],
        "ifm": [
            (("EF003647",), r"(?:^|[;|])\s*schaltabstand\s*([\d,.]+\s*mm)\b"),
            (("EF003587",), r"(?:^|[;|])\s*schaltfrequenz\s*([\d,.]+\s*(?:k)?hz)\b"),
            (("EF009826", "EF001836"), r"(?:^|[;|])\s*messbereich\s*([^;|]+)"),
        ],
    }
    seen = set()
    for row in checked_rows(config["native"]):
        origin = row.get("source_file")
        if origin not in rules or row["group_id"] in seen:
            continue
        seen.add(row["group_id"])
        evidence = original_evidence(row)
        catalog = catalogs[row["version"]]
        cls = catalog["Class"][row["class_id"]]
        possible = cls["features"]
        original = {**row, "evidence": evidence, "split": "train", "source": "Teacher-labelled DirtyInput feature"}
        for codes, pattern in rules[origin]:
            known = [code for code in codes if code in possible]
            match = re.search(pattern, evidence, flags=re.I)
            if len(known) != 1 or not match:
                continue
            code = known[0]
            kind = catalog["Feature"][code]["type"]
            support = feature_options(catalog, possible[code], kind, match.group(1), row["locale"])
            options = feature_options(catalog, possible[code], kind, evidence, row["locale"])
            if len(support) != 1:
                continue
            expected = support[0][0]
            if expected in [value for value, _ in options]:
                yield feature_case(original, catalog, code, expected, options, rng)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    config = read_json(parser.parse_args().config)
    rng = Random(config["seed"])
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    excluded = {row["class_id"] for spec in config["held_out"] for row in checked_rows(spec)}
    sample = [row for row in checked_rows(config["source"]) if row["kind"] == "class"
              and row["source"] == "IXF-derived synthetic" and row["class_id"] not in excluded]
    rng.shuffle(sample)
    identifiers, training = set(), []
    new_count = 0
    for row in sample:
        if row["group_id"] in identifiers:
            continue
        additions = list(train_examples(row, catalogs, rng))
        if not additions:
            continue
        identifiers.add(row["group_id"])
        new_count += len(additions)
        training.extend(additions)
        if new_count >= config["limit"]:
            break
    retention = [row for row in checked_rows(config["retention"]) if row["kind"] == "feature"
                 and row["class_id"] not in excluded]
    training.extend(rng.sample(retention, config["retention_cases"]))
    if config.get("native"):
        training.extend(row for row in native_features(config, catalogs, rng) if row["class_id"] not in excluded)
    rng.shuffle(training)
    validation = []
    unavailable = Counter()
    for spec in config["validation"]:
        for row in checked_rows(spec):
            version, cls, locale = row["version"], row["class_id"], row["locale"]
            catalog = catalogs[version]
            for code, expected in row["features_expected"].items():
                kind = catalog["Feature"][code]["type"]
                feature = catalog["Class"][cls]["features"][code]
                options = feature_options(catalog, feature, kind, row["evidence"], locale)
                if not options or expected not in [value for value, _ in options]:
                    unavailable[spec["path"]] += 1
                validation.append(feature_case({**row, "split": "development"}, catalog, code, expected, options, rng))
    paths = [config["id"] + ".jsonl", config["id"] + "-dev.jsonl"]
    write_rows(paths[0], training)
    write_rows(paths[1], validation)
    result = {"new_decisions": new_count, "new_groups": len(identifiers), "training": len(training),
              "validation": len(validation), "not_offered": unavailable,
              "sources": Counter(row["source"] for row in training),
              "train_sha256": checksum(ARTIFACTS / paths[0]), "dev_sha256": checksum(ARTIFACTS / paths[1])}
    save_json(ARTIFACTS / f'{config["id"]}-summary.json', result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
