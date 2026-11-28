"""Freeze disjoint supplier-shaped families for repeated group title normalization."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_native_retrieval import merge_menu
from hill_panels import menu_views
from hill_physical_variant_panels import FORMAT, inventory
from hill_project_repeated_group_title import projection
from hill_reviewed_material_panels import independent_materials
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import (
    HIERARCHY_FIELDS, AssortmentFields,
)
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


LOCALES = {"nl-NL": ("Naam", "Productnaam"), "de": ("Name", "Bezeichnung"),
           "en": ("Name", "Article Name"), "fr": ("Nom", "Désignation")}


def order(seed, *parts):
    return sha256("|".join(map(str, (seed, *parts))).encode()).digest()


def available_families(catalog, excluded):
    groups = defaultdict(list)
    full_labels = Counter((locale, tuple(literal(label) for label in labels))
                          for path in catalog.leaves for locale in LOCALES
                          if all(labels := catalog.labels(path, locale)))
    for path in catalog.leaves:
        group = path.rpartition("/")[0]
        if group in excluded:
            continue
        for locale in LOCALES:
            labels = catalog.labels(path, locale)
            if not all(labels) or full_labels[locale, tuple(map(literal, labels))] != 1:
                continue
            if literal(labels[-1]) != literal(labels[2]):
                groups[locale, group].append(path)
    return groups


def supported_case(catalog, locale, mode, paths, materials, group, seed):
    rival, conflict = None, None
    if mode == "contradictory supplied material":
        contrasts = [choices for lang, axis, choices in materials.get(group, ())
                     if lang == locale and axis == "material"]
        pairs = [(case, other) for choices in contrasts for case in choices for other in choices
                 if case[0] in paths and other[0] in paths and independent_materials(case[2], other[2])]
        if not pairs:
            return None
        (path, _, _), (rival, _, alternative) = min(pairs, key=lambda pair: order(seed, group, locale, pair))
        conflict = FORMAT[locale][1], alternative
    else:
        ordered = sorted(paths, key=lambda path: order(seed, group, locale, path))
        path = ordered[0]
        if mode == "two distinct supplied names":
            alternatives = [other for other in ordered[1:]
                            if catalog.labels(other, locale)[-1] != catalog.labels(path, locale)[-1]]
            if not alternatives:
                return None
            rival = alternatives[0]
    labels = catalog.labels(path, locale)
    name, other_name = LOCALES[locale]
    fields = [(name, labels[-1]), *zip(HIERARCHY_FIELDS[locale], labels[:3], strict=True)]
    if mode != "single product name":
        title = catalog.labels(rival, locale)[-1] if mode == "two distinct supplied names" else labels[2]
        fields.insert(1, (other_name, title))
    if conflict:
        fields.append(conflict)
    return path, rival, " | ".join(f"{field}: {value}" for field, value in fields)


def populate_panel(catalog, matcher, groups, materials, occupied, retrieve, split, quotas, seed):
    rows = []
    branches = Counter()
    activated = Counter()
    for mode, quota in quotas.items():
        for locale in LOCALES:
            for ordinal in range(quota):
                ordered = sorted((group for (key, group) in groups if key == locale and group not in occupied),
                                 key=lambda group: (branches[group.split("/")[0]],
                                                    order(seed, mode, locale, ordinal, group)))
                for group in ordered:
                    paths = groups[locale, group]
                    found = supported_case(catalog, locale, mode, paths, materials, group, seed + ordinal)
                    if not found:
                        continue
                    path, rival, text = found
                    menu = retrieve({"evidence": text, "language": locale})
                    review = mode in {"two distinct supplied names", "contradictory supplied material"}
                    if review:
                        missing = [item for item in (path, rival) if item not in menu]
                        menu = merge_menu(menu[:8 - len(missing)], missing, menu)
                    elif path not in menu:
                        continue
                    if set(menu) - catalog.nodes.keys() or len(menu) != len(set(menu)):
                        raise ValueError("Confirmation contains invalid shortlist items")
                    after, corroborated = projection(text, menu, matcher)
                    if (mode == "repeated family title" and corroborated != path) or (
                            mode in {"single product name", "two distinct supplied names"} and corroborated):
                        continue
                    rows.append({"id": f"group-title-{split}-{len(rows) + 1:03d}", "group": group,
                                 "language": locale, "fixture_language": locale, "evidence": text,
                                 "challenger_evidence": after, "expected": None if review else path,
                                 "menu": menu, "candidate_menu": menu, "kind": "review" if review else "exact",
                                 "scope_evidence": mode, "format": "synthetic supplier hierarchy fields",
                                 "corroborated_option": corroborated, "source": "Independently frozen catalog fixtures",
                                 "control_paths": [path, rival] if review else []})
                    activated[mode] += bool(corroborated)
                    branches[group.split("/")[0]] += 1
                    occupied.add(group)
                    break
                else:
                    raise ValueError(f"Could not select family for {split}, {mode}, {locale}: {ordinal + 1}/{quota}")
    return rows, activated, branches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    checkpoint = verify_checkpoint(config["adapter"])
    fitted = {row["group"] for row in read_json(checkpoint / "training.json")["events"] if row["group"]}
    excluded = {row["group"] for ref in config["exclude_panels"] for row in normalized_rows(ref)}
    matcher = AssortmentFields(catalog, TITLE_FIELDS | {"nom", "dénomination", "artikelbezeichnung", "product"},
                               DESCRIPTION_FIELDS)
    if any(literal(field) not in matcher.names for fields in LOCALES.values() for field in fields):
        raise ValueError("The fixture layout contains a title field absent from the frozen comparator")
    groups = available_families(catalog, fitted | excluded)
    materials = inventory(catalog)
    weighted, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")

    def retrieve(row):
        return candidate_menus(row, menu_views(weighted, row, terms, evidence_terms), lexical,
                               roles, product_fields)["fused_eight"]

    panels, used = {}, set()
    for split, quotas in config["quotas"].items():
        rows, activations, branches = populate_panel(catalog, matcher, groups, materials, used, retrieve,
                                                     split, quotas, config["seed"] + len(panels))
        verify_panel_exposure({row["id"]: row for row in rows}, checkpoint)
        rows.sort(key=lambda row: order(config["seed"], row["id"]))
        panel = persist(FOLDER / f"{config['id']}-{split}.jsonl.gz", rows)
        panels[split] = {"panel": panel, "suspected_activations": activations, "branches": branches,
                         "modes": Counter(row["scope_evidence"] for row in rows), "training_eligible": False,
                         "languages": Counter(row["language"] for row in rows)}
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"catalog": catalog.version, "panels": panels, "protected_families": len(used),
                      "source_scope": "Catalog-authored normalized fields; control menus may contain both verified alternatives.",
                      "seconds": monotonic() - started})
    update_current(phase=f"Froze {len(used)} protected catalog families for the repeated-title context test",
                   hill_metrics={key: panel["panel"]["records"] for key, panel in panels.items()},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
