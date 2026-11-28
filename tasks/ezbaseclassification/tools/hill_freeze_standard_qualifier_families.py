"""Freeze independent catalog-authored standard variant and conflicting-property cases."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import re
import sys
from time import monotonic

from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


PROPERTIES = {
    "aluminium": ("Aluminium", "aluminium", "aluminium", "aluminium"),
    "kupfer": ("Kupfer", "koper", "copper", "cuivre"),
    "messing": ("Messing", "messing", "brass", "laiton"),
    "stahl": ("Stahl", "staal", "steel", "acier"),
    "edelstahl": ("Edelstahl", "roestvast staal", "stainless steel", "acier inoxydable"),
    "v2a": ("V2A", "RVS A2", "stainless steel A2", "acier inoxydable A2"),
    "v4a": ("V4A", "RVS A4", "stainless steel A4", "acier inoxydable A4"),
    "polyamid": ("Polyamid", "polyamide", "polyamide", "polyamide"),
    "nylon": ("Nylon", "nylon", "nylon", "nylon"),
    "verzinkt": ("galvanisch verzinkt", "elektrolytisch verzinkt", "zinc plated", "zingué"),
    "gelb verzinkt": ("gelb verzinkt", "geel verzinkt", "yellow zinc plated", "zingué jaune"),
    "schwarz verzinkt": ("schwarz verzinkt", "zwart verzinkt", "black zinc plated", "zingué noir"),
    "feuerverzinkt": ("feuerverzinkt", "thermisch verzinkt", "hot-dip galvanized", "galvanisé à chaud"),
    "thermisch verzinkt": ("thermisch verzinkt", "thermisch verzinkt", "hot-dip galvanized", "galvanisé à chaud"),
}
SURFACES = {"verzinkt", "gelb verzinkt", "schwarz verzinkt", "feuerverzinkt", "thermisch verzinkt"}
LANGUAGES = {
    "de": ("Artikelname", "Werkstoff", "Oberfläche"),
    "nl-NL": ("Naam", "Materiaal", "Afwerking"),
    "en": ("Name", "Material", "Finish"),
    "fr": ("Nom", "Matière", "Finition"),
}
CITATION = re.compile(r"\b(?:DIN(?: EN ISO| ISO)?|ISO)\s*[0-9]", re.I)


def eligible_pairs(catalog, protected):
    grouped = defaultdict(lambda: defaultdict(list))
    for leaf in catalog.leaves:
        family = leaf.rpartition("/")[0]
        if family not in protected:
            continue
        german = catalog.labels(leaf, "de")[-1] or ""
        stem, separator, suffix = german.rpartition(", ")
        prop = literal(suffix)
        if not separator or prop not in PROPERTIES or not CITATION.search(stem):
            continue
        axis = "surface" if prop in SURFACES else "material"
        grouped[family, literal(stem), axis][prop].append(leaf)
    families = defaultdict(list)
    for (family, _, axis), values in grouped.items():
        unique = [(prop, leaves[0]) for prop, leaves in values.items() if len(leaves) == 1]
        for index, (a, left) in enumerate(unique):
            for b, right in unique[index + 1:]:
                if PROPERTIES[a] == PROPERTIES[b] or {a, b} == {"nylon", "polyamid"}:
                    continue
                for locale in LANGUAGES:
                    one = (catalog.labels(left, locale)[-1] or "").rpartition(", ")
                    two = (catalog.labels(right, locale)[-1] or "").rpartition(", ")
                    if one[1] and two[1] and literal(one[0]) == literal(two[0]) and CITATION.search(one[0]):
                        families[family].append((locale, axis, one[0], a, left, b, right))
    return families


def key(seed, *parts):
    return sha256("|".join(map(str, (seed, *parts))).encode()).digest()


def choose_families(families, seed, limit, prior_misses):
    languages, axes, branches = Counter(), Counter(), Counter()
    pending = dict(families)
    selections = []
    while pending and len(selections) < limit:
        family, choice = min(
            ((family, choice) for family, choices in pending.items() for choice in choices),
            key=lambda item: (languages[item[1][0]], axes[item[1][1]], branches[item[0].split("/")[0]],
                              not any(path in prior_misses for path in (item[1][4], item[1][6])),
                              key(seed, item[0], item[1])))
        selections.append((family, choice))
        locale, axis = choice[:2]
        languages[locale] += 1
        axes[axis] += 1
        branches[family.split("/")[0]] += 1
        del pending[family]
    return selections


def make_records(catalog, selections, options, prior_misses, split):
    for position, (family, (locale, axis, stem, prop, path, other, foil)) in enumerate(selections, 1):
        if (foil in prior_misses and path not in prior_misses) or (
                (foil in prior_misses) == (path in prior_misses) and position % 2 == 0):
            prop, other, path, foil = other, prop, foil, path
        title, material, surface = LANGUAGES[locale]
        field = surface if axis == "surface" else material
        offset = tuple(LANGUAGES).index(locale)
        positive = f"{title}: {stem} | {field}: {PROPERTIES[prop][offset]}"
        conflict = f"{positive} | {field}: {PROPERTIES[other][offset]}"
        for name, evidence, expected in (("specified", positive, path), ("conflicting", conflict, None)):
            row = {"id": f"standard-qualifier-{split}-{position:03}-{name}", "group": family,
                   "kind": "exact" if expected else "review", "expected": expected, "language": locale,
                   "fixture_language": locale, "format": "synthetic normalized supplier fields",
                   "scope_evidence": f"{name} {axis}", "evidence": evidence,
                   "catalog_evidence": [catalog.labels(leaf, "de")[-1] for leaf in (path, foil)],
                   "source": "Catalog-grounded physical standard variants",
                   "would_cover_prior_miss": expected in prior_misses}
            yield {**row, "menu": options(row)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    checkpoint = verify_checkpoint(config["adapter"])
    trained = {item["group"] for item in read_json(checkpoint / "training.json")["events"]}
    occupied = set(config["exclude_families"])
    for source in config["exclude_panels"]:
        occupied.update(row["group"] for row in normalized_rows(source))
    prior_misses = {row["expected"] for row in normalized_rows(config["prior_misses"])}
    families = eligible_pairs(catalog, {path.rpartition("/")[0] for path in catalog.leaves} - trained - occupied)
    weighted, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")

    def options(row):
        return candidate_menus(row, menu_views(weighted, row, terms, evidence_terms), lexical, roles,
                               product_fields)["fused_eight"]

    panels = {}
    for split, quota in config["quotas"].items():
        selected = choose_families(families, config["seed"] + len(panels), quota, prior_misses)
        if not selected:
            raise ValueError(f"No qualifying families for {split}")
        rows = list(make_records(catalog, selected, options, prior_misses, split))
        verify_panel_exposure({row["id"]: row for row in rows}, checkpoint)
        for family, _ in selected:
            families.pop(family)
        panels[split] = {"panel": persist(FOLDER / f"{config['id']}-{split}.jsonl.gz", rows),
                         "families": len(selected), "quota": quota, "training_eligible": False,
                         "qualifiers": Counter(row["scope_evidence"] for row in rows),
                         "languages": Counter(row["language"] for row in rows),
                         "departments": Counter(family.split("/")[0] for family, _ in selected),
                         "prior_miss_paths": [row["expected"] for row in rows if row["would_cover_prior_miss"]],
                         "exact_options_in_reference": sum(row["expected"] in row["menu"] for row in rows)}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"catalog": catalog.version, "panels": panels, "remaining_families": len(families),
                        "seconds": monotonic() - started})
    update_current(phase=f"Froze independent standard-qualified fixtures across {sum(p['families'] for p in panels.values())} families",
                   hill_metrics={name: stats["families"] for name, stats in panels.items()},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
