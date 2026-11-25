"""Freeze title-identified product references in disjoint protected role panels."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from breadth_datasets import WORDS, folding, make_exact, make_review, order
from breadth_retrieval import WeightedIndex, normalized_rows
from catalog_coverage import CatalogPaths, LOCALIZED
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_scale import parse_batch
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs, bounded_stop, diversity_order
from hill_multiview_menus import candidate_menus, record_measure
from hill_panels import menu_views
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, SOURCE_TASK, update_current


COMPATIBILITY_NOTES = {
    "nl-NL": "Uitvoering in compatibiliteitstabel: {}",
    "en": "Version listed in the compatibility table: {}",
    "fr": "Version figurant dans le tableau de compatibilité : {}",
    "de": "Ausführung aus der Kompatibilitätstabelle: {}",
}


def prepare_families(catalog, descriptor, allowed, seed):
    paths = CatalogPaths(catalog)
    by_family = defaultdict(list)
    for leaf in catalog.leaves:
        by_family[leaf.rpartition("/")[0]].append(leaf)
    templates, variants = [], {}
    for row in normalized_rows(descriptor):
        family, leaf, locale = row["group"], row["expected"], row["fixture_language"]
        if family not in allowed or not leaf or paths.candidates({locale: paths.paths[leaf][locale]}) != {leaf}:
            continue
        key = family, locale
        if key not in variants:
            sorted_leaves = sorted(by_family[family], key=lambda value: order(seed, value))
            variants[key] = {folding(catalog.nodes[item][locale]): item for item in sorted_leaves}
        if len(variants[key]) >= 2:
            templates.append(row)
    return paths, templates, variants


def author_split(catalog, paths, templates, variants, name, sizes, seed, occupied, reference_style):
    count = sizes["reference"] + sizes["clean"] + sizes["review"]
    selected = diversity_order(templates, count, seed, excluded=occupied)
    if len(selected) != count or len({row["group"] for row in selected}) != count:
        raise ValueError(f"The requested {name} family inventory cannot be matched")
    occupied.update(row["group"] for row in selected)
    # Interleave the scenarios after supplier and language balancing.
    shuffled = sorted(selected, key=lambda row: order(seed + 1, row["id"]))
    cases = []
    for index, template in enumerate(shuffled):
        family, leaf, locale = template["group"], template["expected"], template["fixture_language"]
        other_leaves = variants[family, locale]
        title = catalog.nodes[leaf][locale]
        sibling = next(item for label, item in other_leaves.items() if label != folding(title))
        _, _, _, _, unit_text, detail, _, _, excluded = WORDS[locale]
        if index < sizes["reference"] and reference_style == "compatibility":
            case = make_exact(catalog, leaf, locale, 0 if index % 2 else 4, index, None)
            note = COMPATIBILITY_NOTES[locale].format(catalog.nodes[sibling][locale])
            if index % 2:
                case["input"]["description"] = f"{unit_text}. {note}."
                scenario = "compatibility_in_description"
            else:
                case["input"]["attributes"]["Compatibility table"] = note
                scenario = "compatibility_in_separate_field"
            case["rationale"] = "The supplied item is identified in the title or supplied-item field. The compatibility table names a separate product."
        elif index < sizes["reference"]:
            case = make_exact(catalog, leaf, locale, 5, index, sibling)
            note = f"{excluded}: {catalog.nodes[sibling][locale]}."
            if index % 2:
                case["input"]["description"] = f"{unit_text}. {note}"
                scenario = "sold_title_later_reference"
            else:
                case["input"]["description"] = f"{note} {detail}."
                scenario = "sold_title_leading_reference"
            case["rationale"] = "The product title and local category hierarchy identify the supplied leaf. The other caption explicitly describes an excluded item."
        elif index < sizes["reference"] + sizes["clean"]:
            case = make_exact(catalog, leaf, locale, 0, index, None)
            scenario = "clean_title"
        else:
            options = tuple(list(other_leaves.values())[:2])
            case = make_review(catalog, family, options, locale, index % 12, index)
            if len(other_leaves) >= 3 and index % 2:
                third = next(item for item in other_leaves.values() if item not in options)
                case["input"]["description"] = f"{excluded}: {catalog.nodes[third][locale]}. {case['input']['description']}"
            scenario = "ambiguous_variant"
        if case["expected"]:
            case["input"]["attributes"][LOCALIZED[locale][1]] = " / ".join(paths.paths[leaf][locale][:-1])
        cases.append({**case, "id": f"title-role-{name}-{index + 1:04}", "source": template["source"],
                      "format": template["format"], "layout": "supplier product title and detail",
                      "scope_evidence": scenario, "related_reference": sibling if index < sizes["reference"] else None})
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=30)
    sys.path.insert(0, str(RELEASE))
    sys.path.append(str(SOURCE_TASK / "tools"))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields
    from runtime.supplier_input import iter_file_products

    catalog = Catalog(CATALOG)
    reference_style = config.get("reference_style", "explicit")
    if reference_style not in {"explicit", "compatibility"}:
        raise ValueError("The requested product reference style is undefined")
    allowed = set(read_json(ROOT / config["guard"])["family_ids"])
    for descriptor in config["exclude"]:
        allowed.difference_update(row["group"] for row in normalized_rows(descriptor))
    paths, templates, variants = prepare_families(catalog, config["pool"], allowed, config["seed"])
    weighted = WeightedIndex(catalog, terms)
    lexical = ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    occupied = set()
    panels = {}
    for index, (name, sizes) in enumerate(config["splits"].items()):
        cases = author_split(catalog, paths, templates, variants, name, sizes, config["seed"] + 10 * index,
                            occupied, reference_style)
        rejected = Counter()
        with TemporaryDirectory(dir=FOLDER, prefix=f"title-role-{name}-") as temporary:
            rows = [row for _, row in parse_batch(cases, catalog, iter_file_products, Path(temporary), rejected)]
        if len(rows) != len(cases) or rejected:
            raise ValueError(f"The {name} parser round trip lost evidence: {dict(rejected)}")
        related = {case["id"]: case["related_reference"] for case in cases if case["related_reference"]}
        for row in rows:
            if leaf := related.get(row["id"]):
                caption = folding(catalog.nodes[leaf][row["fixture_language"]])
                if f" {caption} " not in f" {folding(row['evidence'])} ":
                    raise ValueError(f"The referenced product was lost in {row['id']}")
        verify_panel_exposure({row["id"]: row for row in rows}, verify_checkpoint(config["checkpoint"]))
        metrics = defaultdict(Counter)
        menus = []
        for row in rows:
            if monotonic() >= stop:
                raise TimeoutError("The complete protected split did not fit the experiment")
            menu_views_by_policy = menu_views(weighted, row, terms, evidence_terms)
            menu = candidate_menus(row, menu_views_by_policy, lexical, roles, product_fields)["fused_eight"]
            record_measure(metrics["all"], menu, menu, row["expected"])
            record_measure(metrics[row["scope_evidence"]], menu, menu, row["expected"])
            menus.append({"id": row["id"], "menus": {"fused_eight": menu}})
        prefix = FOLDER / f"{config['id']}-{name}"
        panels[name] = {
            "panel": persist(prefix.with_name(prefix.name + "-evidence.jsonl.gz"), rows),
            "menus": persist(prefix.with_name(prefix.name + "-menus.jsonl.gz"), menus),
            "fixtures": persist(prefix.with_name(prefix.name + "-fixtures.jsonl.gz"), cases),
            "families": len(rows), "metrics": metrics,
            "formats": Counter(row["format"] for row in rows),
            "languages": Counter(row["fixture_language"] for row in rows),
            "scenarios": Counter(row["scope_evidence"] for row in rows),
        }
        update_current(phase=f"Froze {len(rows)} {name} families for product-role evaluation",
                       hill_metrics={f"{name} protected families": len(rows)}, device="cpu")
    report = {"panels": panels, "protected_families": len(occupied), "training_eligible": False,
              "catalog_version": catalog.version, "catalog_sha256": digest(CATALOG),
              "seconds": monotonic() - started}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, report)
    update_current(phase="Froze disjoint development and confirmation product-role panels",
                   breadth_datasets={"protected product families": len(occupied)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
