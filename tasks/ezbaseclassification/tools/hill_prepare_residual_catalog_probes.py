"""Prepare one new catalog-shaped exact probe for each remaining unobserved class."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import candidate_menus
from hill_native_retrieval import merge_menu
from hill_panels import menu_views
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import (
    HIERARCHY_FIELDS, AssortmentFields,
)
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, PROGRESS, RELEASE, update_current


TITLE = {"nl-NL": "Naam", "en": "Product Name", "de": "Name", "fr": "Désignation"}
NATIVE_STYLE = {"nl-NL": "supplier CSV fields", "en": "spreadsheet fields",
                "de": "DATANORM article fields", "fr": "BMEcat article fields"}


def rank(seed, *items):
    return sha256("|".join(map(str, (seed, *items))).encode()).digest()


def family_waves(cases, seed):
    by_family = defaultdict(deque)
    for case in sorted(cases, key=lambda row: rank(seed, row["expected"])):
        by_family[case["group"]].append(case)
    families = deque(sorted(by_family, key=lambda name: rank(seed, name)))
    while families:
        family = families.popleft()
        yield by_family[family].popleft()
        if by_family[family]:
            families.append(family)


def unique_locales(catalog):
    truth = {locale: {path: tuple(literal(value or "") for value in catalog.labels(path, locale))
                      for path in catalog.leaves} for locale in TITLE}
    counts = {locale: Counter(signatures.values()) for locale, signatures in truth.items()}
    return {path: [locale for locale in TITLE if all(truth[locale][path]) and counts[locale][truth[locale][path]] == 1]
            for path in catalog.leaves}


def evidence(catalog, path, locale, alternate_layout):
    labels = catalog.labels(path, locale)
    title = f"{TITLE[locale]}: {labels[3]}"
    hierarchy = [f"{field}: {value}"
                 for field, value in zip(HIERARCHY_FIELDS[locale], labels[:3], strict=True)]
    if alternate_layout:
        return " | ".join([*hierarchy[:2], title, hierarchy[2]])
    return " | ".join([title, hierarchy[2], *hierarchy[:2]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=25)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    match = AssortmentFields(catalog, TITLE_FIELDS | {"product name"}, DESCRIPTION_FIELDS)
    localized = unique_locales(catalog)
    index, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    checkpoint = verify_checkpoint(config["adapter"])
    events = read_json(checkpoint / "training.json")["events"]
    fitted_groups = {row["group"] for row in events}
    fitted_positive = {row["expected"] for row in events if row["expected"] and row["answer"] != "X"}
    already_exact = {row["expected"] for trace in config["additional_scored_traces"]
                     for row in source_rows(trace) if row["expected"] and row["prediction"] == row["expected"]}
    archived = list(normalized_rows(config["misses"]))
    if len(archived) != len({row["expected"] for row in archived}):
        raise ValueError("The residual inventory repeats an exact class")
    panels, groups, stats, unresolved = defaultdict(list), defaultdict(Counter), Counter(), []
    for old in family_waves(archived, config["seed"]):
        if monotonic() >= stop:
            raise TimeoutError("The complete residual probe preparation did not fit in the bound")
        path, group = old["expected"], old["group"]
        if path in already_exact:
            stats["already directly recovered this session"] += 1
            continue
        scope = ("independent" if old["scope"] == "independent model"
                 else "fitted-leaf-diagnostic" if path in fitted_positive else "unfitted-leaf-diagnostic")
        if scope == "independent" and group in fitted_groups:
            raise ValueError("An independent miss belongs to the training set")
        available = localized[path]
        if not available:
            unresolved.append({"path": path, "reason": "Nonunique full captions in every locale"})
            continue
        prefer = [locale for locale in available if locale != old["fixture_language"]] or available
        for locale in sorted(prefer, key=lambda item: (groups[scope][item], rank(config["seed"], path, item))):
            text = evidence(catalog, path, locale, len(panels[scope]) % 2)
            if match.match(text) == path:
                break
        else:
            unresolved.append({"path": path, "reason": "Complete localized evidence failed independent corroboration"})
            continue
        row = {"evidence": text, "language": locale}
        natural = candidate_menus(row, menu_views(index, row, terms, evidence_terms), lexical, roles,
                                  product_fields)["fused_eight"]
        menu = natural if path in natural else merge_menu(natural[:7], [match.match(text)], natural)
        if len(menu) > 8 or set(menu) - catalog.nodes.keys() or path not in menu:
            raise ValueError("A newly frozen menu has invalid choices")
        panels[scope].append({**row, "id": f"catalog-reprobe-{path.replace('/', '-')}", "expected": path, "group": group,
                              "kind": "exact", "fixture_language": locale, "format": NATIVE_STYLE[locale],
                              "menu": menu, "source": "Catalog-authored exact evidence",
                              "role": "exact product name and separate corroborating hierarchy",
                              "scope_evidence": scope, "natural_menu": natural,
                              "prior_failure": old["mechanism"], "prior_choice_locale": old["fixture_language"],
                              "partition": "protected model evaluation" if scope == "independent" else "catalog conformance"})
        groups[scope][locale] += 1
        stats["probes"] += 1
        stats["exact naturally offered"] += path in natural
        stats["changed fixture language"] += locale != old["fixture_language"]
        if stats["probes"] % 50 == 0:
            update_current(phase=f"Prepared {stats['probes']} remaining exact catalog probes",
                           hill_metrics=dict(stats), device="cpu")
    verify_panel_exposure({row["id"]: row for row in panels["independent"]}, checkpoint)
    reports = {}
    for scope, rows in panels.items():
        reports[scope] = {"plan": persist(FOLDER / f"{config['id']}-{scope}.jsonl.gz", rows),
                          "families": len({row["group"] for row in rows}), "languages": groups[scope],
                          "training_eligible": False}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"catalog": catalog.version, "original_missing": len(archived), "stats": stats,
                        "panels": reports, "unresolved_probes": unresolved, "seconds": monotonic() - started})
    update_current(phase=f"Froze {stats['probes']} new source-shaped probes of prior catalog misses",
                   hill_metrics=dict(stats), provenance={"path": output.relative_to(ROOT).as_posix(),
                                                        "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
