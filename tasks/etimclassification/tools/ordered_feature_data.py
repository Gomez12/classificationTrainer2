"""Assemble typed, grouped ETIM feature decisions with explicit distractors."""

import argparse
from collections import Counter
from random import Random

from runtime.decisions import compact, feature_options, label
from runtime.feature_evidence import FEATURE_ALIASES, axis_values, defined_value, product_evidence
from tools.prepare_cases import ARTIFACTS, balanced, feature_case, supplier_pool, write_rows
from tools.rank_features import ITEM_TERMS, render, value_for
from tools.retrieval_session import checked_rows, checksum, read_json, save_json


def unique_options(options):
    seen = set()
    for option in options:
        value = tuple(option[0]) if isinstance(option[0], list) else option[0]
        if value not in seen:
            seen.add(value)
            yield option


def native(rows, catalogs, rng):
    for row in rows:
        catalog = catalogs[row["version"]]
        evidence = row["evidence"]
        snippets = list(product_evidence(evidence))
        dimensions = axis_values(snippets)
        fields = list(row["features"].items())
        rng.shuffle(fields)
        accepted = 0
        for code, expected in fields:
            spec = catalog["Class"][row["class_id"]]["features"][code]
            kind = catalog["Feature"][code]["type"]
            support = defined_value(catalog, code, spec, row["locale"], snippets, dimensions)
            if len(support) != 1 or support[0][0] != expected:
                continue
            offered = list(unique_options([*support, *feature_options(catalog, spec, kind, evidence, row["locale"])]))
            source = {**row, "source": "Supplier typed evidence with verified field binding"}
            yield feature_case(source, catalog, code, expected, offered, rng)
            accepted += 1
            if accepted >= 4:
                break


def categories(catalog, spec, locale, rng):
    options = [(code, label(catalog["Value"][code], locale)) for code in spec["values"] if code in catalog["Value"]]
    eligible = [(code, value) for code, value in options if compact(value) and compact(value) not in {"other", "none"}]
    if len(eligible) < 2:
        return None
    truth, foil = rng.sample(eligible, 2)
    menu = [truth, foil]
    remaining = [option for option in options if option not in menu]
    menu.extend(rng.sample(remaining, min(4, len(remaining))))
    return truth, foil, menu


def numeric(catalog, spec, kind, locale, rng):
    unit = next(iter(catalog["Unit"].get(spec["unit"], {}).get("symbols", {}).values()), "")
    if unit in {"-", "1"}:
        unit = ""
    value = value_for(kind, unit, rng)
    alternatives = [candidate for _ in range(5) if (candidate := value_for(kind, unit, rng)) != value]
    if not alternatives:
        return None
    truth = (value, render(value, unit, locale, True))
    foil = (alternatives[0], render(alternatives[0], unit, locale, True))
    menu = [truth, *((candidate, render(candidate, unit, locale, True)) for candidate in alternatives)]
    return truth, foil, list(unique_options(menu))


def logical(locale, rng):
    captions = {"de": ("ja", "nein"), "en": ("yes", "no"), "nl": ("ja", "nee"), "fr": ("oui", "non")}
    menu = list(zip((True, False), captions[locale], strict=True))
    truth, foil = rng.sample(menu, 2)
    return truth, foil, menu


def synth_features(row, catalogs, rng, split):
    catalog = catalogs[row["version"]]
    cls = catalog["Class"][row["class_id"]]
    locale = row["locale"]
    fields = list(cls["features"])
    rng.shuffle(fields)
    active = set()
    for code in fields:
        feature = catalog["Feature"][code]
        kind = feature["type"]
        if kind in active:
            continue
        spec = cls["features"][code]
        if kind == "Alphanumeric":
            choices = categories(catalog, spec, locale, rng)
        elif kind in {"Numeric", "Range"}:
            choices = numeric(catalog, spec, kind, locale, rng)
        elif kind == "Logical":
            choices = logical(locale, rng)
        else:
            continue
        if not choices:
            continue
        selected, distractor, menu = choices
        names = FEATURE_ALIASES.get(code) if locale == "de" else None
        field = names[0] if names else label(feature, locale)
        title = label(cls, locale)
        item, accessory = ITEM_TERMS[locale]
        product_property = f"{item}: {field} = {selected[1]}"
        accessory_property = f"{accessory}: {field} = {distractor[1]}"
        if split == "development":
            detail = " | ".join([accessory_property, product_property])
        else:
            detail = " | ".join(rng.sample([product_property, accessory_property], 2))
        source = {**row, "source": "Catalog field and accessory contrast synthetic", "split": split}
        positive = {**source, "evidence": f"{title} | {detail}"}
        negative = {**source, "evidence": f"{title} | {accessory_property}"}
        alternative_menu = [option for option in menu if option[0] != selected[0]]
        if kind == "Logical":
            alternative_menu = menu
        yield feature_case(positive, catalog, code, selected[0], menu.copy(), rng)
        yield feature_case(negative, catalog, code, None, alternative_menu, rng)
        active.add(kind)
        if len(active) >= 3:
            break


def split_sources(cfg, catalogs, rng, blocked_groups, blocked_evidence):
    samples = []
    codes = set()
    for version, catalog in reversed(list(catalogs.items())):
        for code, cls in catalog["Class"].items():
            if not cls["features"]:
                continue
            samples.append({"version": version, "locale": rng.choice(("de", "de", "en", "nl", "fr")),
                            "class_id": code, "catalog_group": cls["group"], "group_id": f"feature-catalog:{code}",
                            "id": f"feature-catalog:{code}"})
    rng.shuffle(samples)
    candidates = []
    for row in samples:
        if row["class_id"] not in codes:
            codes.add(row["class_id"])
            candidates.append(row)
    held = balanced(candidates, cfg["development_groups"], 1, cfg["seed"])
    held_groups = blocked_groups | {row["group_id"] for row in held}
    training = balanced((row for row in candidates if row["group_id"] not in held_groups),
                        cfg["catalog_groups"], 1, cfg["seed"] + 1)
    train = [case for row in training for case in synth_features(row, catalogs, rng, "train")]
    dev = [case for row in held for case in synth_features(row, catalogs, rng, "development")]
    products, _ = supplier_pool(catalogs)
    trusted = balanced((row for row in products if row["split"] == "train" and row["features"]
                        and row["locale"] in ITEM_TERMS and row["group_id"] not in blocked_groups
                        and compact(row["evidence"]) not in blocked_evidence),
                       cfg["native_samples"], 1, cfg["seed"] + 2)
    return train + list(native(trusted, catalogs, rng)), dev


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    cfg = read_json(parser.parse_args().config)
    rng = Random(cfg["seed"])
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    observed = [row for spec in cfg["exclude"] for row in checked_rows(spec)]
    groups = {row["group_id"] for row in observed}
    evidence = {compact(row["evidence"]) for row in observed if row.get("evidence")}
    train, development = split_sources(cfg, catalogs, rng, groups, evidence)
    retention = checked_rows(cfg["retention"])
    rows = [row for row in retention if row["kind"] == "feature" and row["options"] and row["group_id"] not in groups]
    train.extend(rng.sample(rows, min(cfg["retention_cases"], len(rows))))
    reports = {}
    for split, data in (("train", train), ("development", development)):
        rng.shuffle(data)
        name = f'{cfg["id"]}-{split}.jsonl'
        write_rows(name, data)
        reports[split] = {"path": name, "sha256": checksum(ARTIFACTS / name), "decisions": len(data),
                          "groups": len({r["group_id"] for r in data}), "families": len({r["catalog_group"] for r in data}),
                          "decisions_by_source": dict(Counter(r["source"] for r in data)),
                          "not_supported": sum(r["target"] is None for r in data)}
        print(split, reports[split], flush=True)
    if {r["group_id"] for r in train} & {r["group_id"] for r in development}:
        raise ValueError("Feature training and development reuse a group")
    save_json(ARTIFACTS / f'{cfg["id"]}.json', reports)


if __name__ == "__main__":
    main()
