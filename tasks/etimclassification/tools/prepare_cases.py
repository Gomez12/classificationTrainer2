"""Build matched, group-disjoint training and comparison decisions."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from runtime.decisions import (CHOICES, CLASS_LIMIT, RELEASE, UNKNOWN, ClassSearch, class_prompt,
                               compact, feature_options, feature_prompt, label, typed_values)

ARTIFACTS = Path("../../.artifacts/etimclassification")
SEED = 2712


def read_rows(name):
    with (ARTIFACTS / name).open() as stream:
        return [json.loads(line) for line in stream]


def write_rows(name, rows):
    with (ARTIFACTS / name).open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=True) + "\n")


def partition(value):
    suffix = int(sha256(value.encode()).hexdigest()[:8], 16) % 100
    return "confirmation" if suffix < 9 else "development" if suffix < 20 else "train"


def supplier_pool(catalogs):
    rows = read_rows("supplier.jsonl")
    parents = {}

    def root(key):
        parents.setdefault(key, key)
        while key != parents[key]:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for row in rows:
        group = root(row["group_id"])
        identity = "pid:" + compact(row["manufacturer"] or row["supplier_id"] or row["source"]) + ":" + row["product_id"]
        for key in [identity, *([f'gtin:{row["gtin"]}'] if row["gtin"].isdigit() and len(row["gtin"]) >= 8 else [])]:
            other = root(key)
            parents[max(group, other)] = min(group, other)
            group = min(group, other)

    unique, rejected = {}, Counter()
    for row in rows:
        group_id = root(row["group_id"])
        for system, class_id, raw in row["annotations"]:
            match = RELEASE.fullmatch(system.strip())
            release = f"{match.group(1)}.0" if match else ""
            catalog = catalogs.get(release)
            if not catalog or class_id not in catalog["Class"]:
                rejected["invalid_or_unsupported_class"] += 1
                continue
            cls = catalog["Class"][class_id]
            features = {}
            ambiguous = set()
            for code, values in raw:
                if not values or values == ["-"]:
                    continue
                spec = cls["features"].get(code)
                if not spec or code not in catalog["Feature"]:
                    rejected["unassigned_feature"] += 1
                    continue
                kind = catalog["Feature"][code]["type"]
                value = typed_values(kind, values)
                if value is None or (kind == "Alphanumeric" and value not in spec["values"]):
                    rejected["invalid_feature_value"] += 1
                    continue
                if code in features and features[code] != value:
                    ambiguous.add(code)
                features[code] = value
            for code in ambiguous:
                features.pop(code)
            for locale, evidence in row["evidence"].items():
                if not evidence or len(compact(evidence)) < 8:
                    continue
                key = (group_id, row["product_id"], release, locale, class_id)
                candidate = {"id": row["row_id"], "group_id": group_id, "class_id": class_id,
                             "version": release, "locale": locale or "und", "evidence": evidence[:720],
                             "source": row["source"], "features": features,
                             "catalog_group": cls["group"], "split": partition(group_id)}
                if key not in unique or len(evidence) > len(unique[key]["evidence"]):
                    unique[key] = candidate
    return list(unique.values()), rejected


def balanced(rows, cap, per_group, seed, group_field="group_id"):
    if cap == 0:
        return []
    rng = Random(seed)
    rows = list(rows)
    rng.shuffle(rows)
    out = []
    counts = Counter()
    strata = defaultdict(list)
    for row in rows:
        strata[row["version"], row["catalog_group"], row["locale"]].append(row)
    while strata and len(out) < cap:
        for stratum in list(strata):
            queue = strata[stratum]
            row = queue.pop()
            if not queue:
                del strata[stratum]
            key = row[group_field], row["version"]
            if counts[key] < per_group:
                out.append(row)
                counts[key] += 1
                if len(out) == cap:
                    break
    return out


def decision(row, prompt, expected, options, kind, target, **fields):
    return {**{key: row[key] for key in ("id", "group_id", "class_id", "version", "locale", "source",
                                        "catalog_group", "split")},
            "prompt": prompt, "answer": UNKNOWN if expected not in options else CHOICES[options.index(expected)],
            "options": options, "kind": kind, "target": target, **fields}


def classify_case(row, catalogs, search, rng, train=False):
    catalog = catalogs[row["version"]]
    expected = row["class_id"]
    options = search.lookup(row["version"], row["evidence"])
    if not options:
        return None
    if train:
        if rng.random() < .08:
            options = [code for code in options if code != expected]
        elif expected not in options:
            options = [expected, *options[:CLASS_LIMIT - 1]]
        rng.shuffle(options)
    prompt = class_prompt(catalog, row["version"], row["evidence"], options, row["locale"])
    return decision(row, prompt, expected, options, "class", expected,
                    retrieval_rank=options.index(expected) + 1 if expected in options else None)


def synthetic(catalogs, occupied, rng):
    rows = []
    for release, catalog in catalogs.items():
        for code, cls in catalog["Class"].items():
            if code in occupied:
                continue
            group = "synthetic:" + code
            split = partition(group)
            attrs = list(cls["features"])
            rng.shuffle(attrs)
            locale = rng.choice(sorted({lang.lower().split("-")[0] for lang in cls["labels"]}))
            caption = label(cls, locale)
            if not attrs or not caption:
                continue
            feature = next((key for key in attrs if key in catalog["Feature"]), None)
            if not feature:
                continue
            spec = cls["features"][feature]
            entry = catalog["Feature"][feature]
            kind, name = entry["type"], label(entry, locale)
            unit = next(iter(catalog["Unit"].get(spec["unit"], {}).get("symbols", {}).values()), "")
            if kind == "Alphanumeric" and spec["values"]:
                expected = rng.choice(spec["values"])
                value = label(catalog["Value"][expected], locale) if expected in catalog["Value"] else ""
            elif kind == "Logical":
                expected = rng.choice([True, False])
                value = {"en": ("yes", "no"), "nl": ("ja", "nee"), "fr": ("oui", "non")}.get(locale, ("yes", "no"))[not expected]
            elif kind == "Numeric":
                expected = rng.randint(2, 99)
                value = f"{expected} {unit}".strip()
            elif kind == "Range":
                start = rng.randint(2, 50)
                expected = [start, start + rng.randint(3, 49)]
                value = f"{expected[0]} to {expected[1]} {unit}".strip()
            else:
                continue
            if not value:
                continue
            prefixes = {"nl": ("Artikel", "Product", "Productnaam"), "fr": ("Produit", "Article", "Désignation")}
            prefix = rng.choice(prefixes.get(locale, ("Item", "Product", "Order description", "Catalog entry")))
            evidence = rng.choice((f"{prefix}: {caption} | {name}: {value}",
                                   f"{caption} | {name} = {value}",
                                   f"{name}: {value} | {caption}"))
            if split == "train" and locale == "en" and cls["synonyms"] and rng.random() < .35:
                alternatives = [item for item in cls["synonyms"] if len(compact(item)) >= 5]
                if alternatives:
                    evidence = evidence.replace(caption, rng.choice(alternatives), 1)
            options = feature_options(catalog, spec, kind, evidence, locale)
            if expected not in [item[0] for item in options]:
                continue
            row = {"id": f"{release}:{code}", "group_id": group, "class_id": code, "version": release,
                   "locale": locale, "source": "IXF-derived synthetic", "evidence": evidence,
                   "catalog_group": cls["group"], "split": split}
            rows.append((row, feature, expected, options))
    return rows


def authored_cases(catalogs, search, entries, rng):
    cases = []
    for entry in entries:
        for release in entry["versions"]:
            catalog = catalogs[release]
            cls = catalog["Class"][entry["class_id"]]
            row = {**entry, "group_id": "authored:" + entry["id"], "version": release,
                   "split": "authored", "catalog_group": cls["group"], "source": "Teacher-authored synthetic"}
            case = classify_case(row, catalogs, search, rng)
            if case:
                cases.append(case)
            for code, expected in entry["features"].items():
                spec = cls["features"].get(code)
                if not spec:
                    continue
                kind = catalog["Feature"][code]["type"]
                choices = feature_options(catalog, spec, kind, row["evidence"], row["locale"])
                cases.append(feature_case(row, catalog, code, expected, choices, rng))
    return cases


def feature_case(row, catalog, code, expected, options, rng):
    rng.shuffle(options)
    prompt = feature_prompt(catalog, row["version"], row["evidence"], row["class_id"],
                            code, options, row["locale"])
    return decision(row, prompt, expected, [value for value, _ in options], "feature", expected, feature_id=code)


def real_features(row, catalog, rng):
    cls = catalog["Class"][row["class_id"]]
    candidates = []
    for code, expected in row["features"].items():
        kind = catalog["Feature"][code]["type"]
        options = feature_options(catalog, cls["features"][code], kind, row["evidence"], row["locale"])
        if kind == "Logical" or expected not in [value for value, _ in options]:
            continue
        # Require visible support before treating a supplier value as a training target.
        if kind in {"Numeric", "Range"} and not cls["features"][code]["unit"]:
            continue
        candidates.append((code, expected, options))
    rng.shuffle(candidates)
    return candidates[:2]


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protected-input", action="store_true")
    protected_input = parser.parse_args().protected_input
    rng = Random(SEED)
    catalogs = json.loads((ARTIFACTS / "catalogs.json").read_text())
    pool, rejected = supplier_pool(catalogs)
    print(f"Catalog-validated supplier records: {len(pool)}", flush=True)
    if protected_input:
        for row in pool:
            if row["source"].startswith("GoldenInputData/"):
                row["split"] = "protected" if partition(row["group_id"]) == "confirmation" else "reserved"
    training = balanced((row for row in pool if row["split"] == "train"), 8500, 2, SEED)
    search = ClassSearch(catalogs, training)
    write_rows("retrieval.jsonl", training)
    path = Path("datasets/checkdata/goldensynthetic/authored-confirmation-v1.json")
    authored = json.loads(path.read_text())
    generated = synthetic(catalogs, {row["class_id"] for row in pool + authored}, rng)
    synthetic_by_id = {row["id"]: (code, expected, choices) for row, code, expected, choices in generated}
    report = {"seed": SEED, "protected_input": protected_input, "supplier_label_rejections": rejected, "supplier_pool": len(pool), "splits": {}}
    for split, cap, generated_cap in (("train", 5300, 2300), ("development", 240, 110),
                                       ("confirmation", 300, 180), ("protected", 260, 0)):
        selected = balanced((row for row in pool if row["split"] == split), cap,
                            2 if split == "train" else 1, SEED)
        selected_synthetic = balanced((row for row, *_ in generated if row["split"] == split),
                                       generated_cap, 1, SEED)
        cases = []
        for row in selected:
            case = classify_case(row, catalogs, search, rng, train=split == "train")
            if case:
                cases.append(case)
            for code, expected, choices in real_features(row, catalogs[row["version"]], rng):
                cases.append(feature_case(row, catalogs[row["version"]], code, expected, choices, rng))
        for index, row in enumerate(selected_synthetic):
            catalog = catalogs[row["version"]]
            case = classify_case(row, catalogs, search, rng, train=split == "train")
            if case:
                cases.append(case)
            code, expected, choices = synthetic_by_id[row["id"]]
            cases.append(feature_case(row, catalog, code, expected, choices, rng))
            if index % 3 == 0:
                blank = {**row, "evidence": f"Item: {label(catalog['Class'][row['class_id']])}. See data sheet."}
                cases.append(feature_case(blank, catalog, code, None, choices.copy(), rng))
        rng.shuffle(cases)
        write_rows(split + ".jsonl", cases)
        print(f"{split}: {len(cases)} decisions", flush=True)
        report["splits"][split] = {"decisions": len(cases), "groups": len({row["group_id"] for row in cases}),
                                   "families": len({row["catalog_group"] for row in cases}),
                                   "synthetic_groups": len({row["group_id"] for row in selected_synthetic}),
                                   "kinds": Counter(row["kind"] for row in cases),
                                   "releases": Counter(row["version"] for row in cases),
                                   "locales": Counter(row["locale"] for row in cases),
                                   "sha256": sha256((ARTIFACTS / (split + ".jsonl")).read_bytes()).hexdigest()}
    independent = authored_cases(catalogs, search, authored, rng)
    write_rows("authored.jsonl", independent)
    report["splits"]["authored"] = {
        "decisions": len(independent), "groups": len({row["group_id"] for row in independent}),
        "families": len({row["catalog_group"] for row in independent}),
        "sha256": sha256((ARTIFACTS / "authored.jsonl").read_bytes()).hexdigest(),
    }
    (ARTIFACTS / "dataset-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
