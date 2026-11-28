"""Freeze catalog-grounded material and construction contrasts in separate families."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
import re
import sys
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


MATERIALS = {
    "nl-NL": ("messing", "koper", "aluminium", "staal", "rvs", "kunststof", "nylon", "rubber", "polyamide",
              "rvs a1", "rvs a2", "rvs a4", "polypropyleen", "pvc", "brons"),
    "de": ("messing", "kupfer", "aluminium", "stahl", "edelstahl", "kunststoff", "nylon", "gummi",
           "polyamid", "a1", "v2a", "v4a", "polypropylen", "pvc", "bronze"),
    "en": ("brass", "copper", "aluminium", "steel", "stainless steel", "plastic", "nylon", "rubber",
           "polyamide", "stainless steel a1", "stainless steel a2", "stainless steel a4", "polypropylene", "pvc", "bronze"),
    "fr": ("laiton", "cuivre", "aluminium", "acier", "acier inoxydable", "plastique", "nylon", "caoutchouc",
           "polyamide", "acier inoxydable a1", "acier inoxydable a2", "acier inoxydable a4", "polypropylène", "pvc", "bronze"),
}
CONSTRUCTION = {
    "nl-NL": ("eenrijig", "tweerijig", "met beschermplaatje", "met beschermplaatjes"),
    "de": ("einreihig", "zweireihig", "mit schutzplatte", "mit schutzplatten"),
    "en": ("single-row", "double-row", "with protective plate", "with protective plates"),
    "fr": ("à une rangée", "à deux rangées", "avec protection", "avec protections"),
}
FORMAT = {
    "nl-NL": ("Naam", "Materiaal", "Uitvoering", "Omschrijving", "Andere uitvoering, apart leverbaar"),
    "de": ("Artikelname", "Werkstoff", "Ausführung", "Beschreibung", "Andere Ausführung, separat lieferbar"),
    "en": ("Name", "Material", "Construction", "Description", "Separate version, supplied separately"),
    "fr": ("Nom", "Matière", "Construction", "Description", "Version distincte, fournie séparément"),
}
GRADE_ALIASES = {"a1": "Edelstahl A1", "v2a": "Edelstahl A2", "v4a": "Edelstahl A4"}


def family(path):
    return path.rpartition("/")[0]


def priority(seed, *parts):
    return sha256("|".join(map(str, (seed, *parts))).encode()).digest()


def suffix_patterns():
    for locale in FORMAT:
        for axis, values in (("material", MATERIALS[locale]), ("construction", CONSTRUCTION[locale])):
            choices = "|".join(re.escape(value) for value in sorted(values, key=len, reverse=True))
            yield locale, axis, re.compile(rf"(?:,\s*|\s+)({choices})$", re.IGNORECASE)


def inventory(catalog):
    stems = defaultdict(lambda: defaultdict(list))
    patterns = list(suffix_patterns())
    for leaf in catalog.leaves:
        for locale, axis, pattern in patterns:
            caption = catalog.labels(leaf, locale)[-1]
            if not caption:
                continue
            match = pattern.search(caption)
            if match and (stem := caption[:match.start()].rstrip(", ")):
                stems[family(leaf), locale, axis, literal(stem)][literal(match[1])].append((leaf, stem, match[1]))
    by_family = defaultdict(list)
    for (parent, locale, axis, _), variants in stems.items():
        choices = [entries[0] for entries in variants.values() if len(entries) == 1]
        if len(choices) >= 2:
            by_family[parent].append((locale, axis, choices))
    return by_family


def select(pool, allowed, limit, seed):
    available = {name: entries for name, entries in pool.items() if name in allowed}
    branches, languages, axes = Counter(), Counter(), Counter()
    chosen = []
    while available and len(chosen) < limit:
        candidates = ((parent, locale, axis, choices) for parent, entries in available.items()
                      for locale, axis, choices in entries)
        parent, locale, axis, choices = min(
            candidates, key=lambda item: (axes[item[2]], branches[item[0].split("/", 1)[0]], languages[item[1]],
                                         priority(seed, item[0], item[1], item[2], item[3][0][0])))
        chosen.append((parent, locale, axis, choices))
        branches[parent.split("/", 1)[0]] += 1
        languages[locale] += 1
        axes[axis] += 1
        del available[parent]
    return chosen


def case_evidence(locale, axis, name, value, other_name, other_value, mode):
    title_key, material_key, design_key, detail_key, excluded = FORMAT[locale]
    key = material_key if axis == "material" else design_key
    if locale == "de":
        value = GRADE_ALIASES.get(literal(value), value)
        other_value = GRADE_ALIASES.get(literal(other_value), other_value)
    fields = [(title_key, name), (key, value)]
    if mode == "contradictory sold attributes":
        fields.append((key, other_value))
    elif mode == "separate offered variant":
        fields.append((detail_key, f"{excluded}: {other_name}."))
    return " | ".join(f"{field}: {text}" for field, text in fields)


def article(split, index, shape, catalog, by_section, all_paths, rng, mode, position):
    group, locale, axis, choices = shape
    (target, name, value), (foil, _, contrast) = rng.sample(choices, 2)
    alternatives = [path for path, _, _ in choices if path not in (target, foil)]
    peers = [path for path in by_section[group.rpartition("/")[0]] if path not in (target, foil, *alternatives)]
    menu = [foil, *rng.sample(alternatives, min(3, len(alternatives)))]
    menu.extend(rng.sample(peers, min(7 - len(menu), len(peers))))
    while len(menu) < 7:
        alternative = rng.choice(all_paths)
        if alternative not in (target, *menu):
            menu.append(alternative)
    rng.shuffle(menu)
    menu.insert(position, target)
    review = mode == "contradictory sold attributes"
    evidence = case_evidence(locale, axis, name, value, catalog.nodes[foil][locale], contrast, mode)
    return {"id": f"physical-variant-{split}-{index:04}", "group": group, "expected": None if review else target,
            "language": locale, "fixture_language": locale, "kind": "review" if review else "exact",
            "source": "synthetic catalog evidence", "format": "synthetic normalized supplier fields",
            "evidence": evidence, "scope_evidence": mode, "training_variant": mode, "axis": axis,
            "possible_leaves": [target, foil] if review else [], "required_distractors": [foil], "menu": menu}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    checkpoint = verify_checkpoint(config["adapter"])
    fitted = {row["group"] for row in read_json(checkpoint / "training.json")["events"]}
    protected = set(read_json(ROOT / config["protected_groups"])["family_ids"])
    if fitted & protected:
        raise ValueError("The reference checkpoint contains protected families")
    available = inventory(catalog)
    all_paths = tuple(catalog.leaves)
    sections = defaultdict(list)
    for path in all_paths:
        sections[family(family(path))].append(path)
    reports = {}
    used = set(config["exclude_families"])
    pending_protected = sum(sum(quotas.values()) for split, quotas in config["splits"].items() if split != "training")
    for offset, (split, quotas) in enumerate(config["splits"].items()):
        seed = config["seed"] + offset
        rng, positions = Random(seed), Counter()
        pool = fitted if split == "training" else protected
        requested = sum(quotas.values())
        capacity = requested
        if split != "training":
            remaining = len(available.keys() & (pool - used))
            capacity = min(requested, round(remaining * requested / pending_protected))
            pending_protected -= requested
        selected = select(available, pool - used, capacity, seed)
        review_limit = min(quotas["review"], round(len(selected) * quotas["review"] / requested))
        cases = []
        for index, shape in enumerate(selected):
            mode = ("contradictory sold attributes" if index < review_limit else
                    "separate offered variant" if index % 2 else "explicit physical property")
            position = positions[shape[1], mode] % 8
            positions[shape[1], mode] += 1
            cases.append(article(split, index + 1, shape, catalog, sections, all_paths, rng, mode, position))
        if not cases:
            raise ValueError(f"No eligible physical contrast families remain for {split}")
        if split != "training":
            verify_panel_exposure({row["id"]: row for row in cases}, checkpoint)
        used.update(row["group"] for row in cases)
        rng.shuffle(cases)
        reports[split] = {"panel": persist(FOLDER / f"{config['id']}-{split}.jsonl.gz", cases),
                          "training_eligible": split == "training", "quota": quotas,
                          "kinds": Counter(row["kind"] for row in cases),
                          "axes": Counter(row["axis"] for row in cases),
                          "languages": Counter(row["language"] for row in cases),
                          "branches": Counter(row["group"].split("/", 1)[0] for row in cases)}
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"catalog": catalog.version, "eligible_training_families": len(available.keys() & fitted),
                      "eligible_protected_families": len(available.keys() & protected),
                      "panels": reports, "seconds": monotonic() - started})
    update_current(phase=f"Froze {sum(item['panel']['records'] for item in reports.values())} separate-family physical contrasts",
                   hill_metrics={name: report["panel"]["records"] for name, report in reports.items()},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
