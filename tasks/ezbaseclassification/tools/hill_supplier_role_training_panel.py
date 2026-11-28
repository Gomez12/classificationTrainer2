"""Build disjoint fitting-only cases for supplier statements about sold variants."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import chain
from pathlib import Path
from random import Random
import sys
from time import monotonic

from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_department_collision_fit import verify_training_families
from hill_downloaded_layout_golden import inventory
from hill_evaluate import verify_checkpoint
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_native_retrieval import merge_menu
from hill_panels import menu_views
from hill_supplier_role_layout_panels import KINDS, fixture_rows
from teacher import FOLDER, RELEASE, update_current


TRAINING_DETAILS = {
    "nl-NL": ("Dit artikel wordt geleverd als {}. {} is een andere bestelregel.",
              "{} hoort uitsluitend bij de vergelijking. De titel omschrijft het verkochte product.",
              "De bevestiging vermeldt als te leveren uitvoering: {}.",
              "Opties zijn {} of {}. De bestelling vermeldt geen uitvoering."),
    "de": ("Der Lieferschein nennt {}. {} ist getrennt zu bestellen.",
           "{} ist nur ein Vergleichsmuster. Verkauft wird der Artikel aus der Überschrift.",
           "Laut Auftragsbestätigung wird {} geliefert.",
           "Zur Wahl stehen {} oder {}. Der Auftrag bezeichnet keine Ausführung."),
    "en": ("The delivery note specifies {}. {} is ordered separately.",
           "{} is a comparison model. The named product alone is supplied.",
           "The order confirmation lists {} as the supplied item.",
           "The available versions are {} or {}. No order line names a version."),
    "fr": ("Le bordereau prévoit {}. Le modèle {} se commande séparément.",
           "{} figure seulement à titre de comparaison. Seul le produit du titre est livré.",
           "La confirmation de commande désigne {} comme article à livrer.",
           "Les variantes sont {} ou {}. Aucune variante n'est commandée."),
}


def training_evidence(row, catalog):
    locale = row["fixture_language"]
    kind = KINDS.index(row["scope_evidence"])
    first = row["expected"] or row["possible_leaves"][0]
    second = row["contrast"]
    target, alternate = (catalog.labels(path, locale)[-1] for path in (first, second))
    values = (target, alternate) if kind in (0, 3) else (alternate,)
    detail = TRAINING_DETAILS[locale][kind].format(*values)
    return f"Name: {row['name']} | Description: {detail}", first, second


def prepare(config, catalog, fitted, protected, retrieve):
    excluded = {case["group"] for case in chain.from_iterable(
        normalized_rows(panel) for panel in config["exclude_panels"])}
    available, captions = inventory(catalog)
    available = {group: leaves for group, leaves in available.items() if group in fitted - protected}
    rows = []
    for case in fixture_rows(catalog, available, captions, excluded, config["layout_quotas"], "training", config["seed"]):
        evidence, first, second = training_evidence(case, catalog)
        row = {**case, "evidence": evidence, "language": case["fixture_language"]}
        menu = merge_menu([first, second], retrieve(row), width=8)
        if len(menu) != 8:
            raise ValueError("Training requires eight distinct current catalog options")
        seed = sha256(f"{config['seed']}|{row['group']}".encode()).digest()
        Random(seed).shuffle(menu)
        rows.append({**row, "menu": menu})
    verify_training_families(rows, fitted, protected)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    weights, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    role_index = RoleRetrieval(catalog, lexical, "role_chars")
    parent = verify_checkpoint(config["adapter"])
    fitted = {event["group"] for event in read_json(parent / "training.json")["events"]}
    protected = set(read_json(ROOT / config["protected_families"])["family_ids"])

    def retrieve(row):
        return candidate_menus(row, menu_views(weights, row, terms, evidence_terms),
                               lexical, role_index, product_fields)["fused_eight"]

    rows = prepare(config, catalog, fitted, protected, retrieve)
    path = FOLDER / f"{config['id']}.json"
    training = persist(path.with_suffix(".jsonl.gz"), rows)
    metrics = {"cases": len(rows), "distinct_inherited_families": len({row["group"] for row in rows}),
               "categories": Counter(row["scope_evidence"] for row in rows),
               "languages": Counter(row["language"] for row in rows),
               "training_answer_positions": Counter(row["menu"].index(row["expected"]) + 1 for row in rows if row["expected"]),
               "departments": len({row["group"].split("/")[0] for row in rows})}
    write_json(path, {"catalog": catalog.version, "training": training, "metrics": metrics,
                      "training_eligible": True, "protected_groups_excluded": True,
                      "seconds": monotonic() - started})
    update_current(phase=f"Froze {len(rows)} source-role examples on previously fitted training-only families",
                   hill_metrics={"fitting-only supplier role cases": len(rows)}, device="cpu",
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)})


if __name__ == "__main__":
    main()
