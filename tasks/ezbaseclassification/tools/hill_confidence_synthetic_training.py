"""Freeze training-only calibration articles on previously unused catalog families."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from breadth_datasets import LOCALES, expand_inventory, order
from breadth_retrieval import WeightedIndex
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_scale import parse_batch
from hill_confidence_fit import rows
from hill_evaluate import verify_checkpoint
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from teacher import FOLDER, RELEASE, SOURCE_TASK, update_current


DESCRIPTIONS = {
    "nl-NL": (
        "Dit is de losse verpakking van het artikel uit de titel.",
        "In de prijslijst staat deze uitvoering als aparte bestelregel: {}.",
        "Op de foto staat ook {}. Dat artikel heeft een eigen bestelnummer.",
        "Bestelregel zonder uitvoeringscode. Mogelijke artikelen: {} of {}.",
    ),
    "fr": (
        "Ce conditionnement individuel correspond au produit du titre.",
        "La ligne tarifaire désigne précisément le produit suivant : {}.",
        "La photo montre également {}. Le produit illustré a une référence distincte.",
        "Ligne de commande sans code de version. Articles possibles : {} ou {}.",
    ),
    "en": (
        "This single-item pack contains the product named in the title.",
        "The price list identifies this order line as the following item: {}.",
        "The photograph also shows {}. The pictured item has a separate order code.",
        "Order line lacks a variant code. Available products on this line: {} or {}.",
    ),
    "de": (
        "Die Einzelverpackung enthält den in der Kopfzeile benannten Artikel.",
        "Die Preisliste nennt in dieser Bestellzeile genau folgende Ausführung: {}.",
        "Das Foto zeigt auch {}. Der abgebildete Artikel hat eine eigene Bestellnummer.",
        "Bestellzeile ohne Ausführungscode. Mögliche Artikel: {} oder {}.",
    ),
}


def authored_case(catalog, leaves, locale, variant, control):
    leaf = leaves[0]
    family = leaf.rpartition("/")[0]
    label = catalog.nodes[leaf][locale]
    parent = catalog.nodes[family][locale]
    direct, listed, pictured, variants = DESCRIPTIONS[locale]
    neighbor = catalog.nodes[leaves[1]][locale] if len(leaves) > 1 else None
    if control:
        title, description = parent, variants.format(label, neighbor)
    elif variant == 1:
        title, description = parent, listed.format(label)
    elif variant == 2 and neighbor is not None:
        title, description = label, pictured.format(neighbor)
    else:
        title, description = label, direct
    return {
        "group": family, "expected": None if control else leaf, "language": locale,
        "kind": "unselected_order_variant" if control else "individual_order_line",
        "possible_leaves": leaves[:2] if control else [],
        "rationale": "The ordered variant is unspecified." if control else "The item sold on this line is explicit.",
        "input": {"name": title, "description": description, "attributes": {"Brand": "Productline"}},
    }


def fixtures(catalog, inventory, config):
    forms = ("flat-json", "supplier-xlsx", "supplier-tsv", "webshop-xml", "webshop-zip-xml")
    seed = config["seed"]
    groups = {
        group: sorted((leaf for leaf in leaves if all(all(catalog.labels(leaf, tag)) for tag in LOCALES)),
                      key=lambda leaf: order(seed, leaf))
        for group, leaves in inventory.items()
    }
    groups = {group: leaves for group, leaves in groups.items() if leaves}
    branches = Counter()
    kind_counts = Counter()
    for index in range(config["records"]):
        locale = LOCALES[index % len(LOCALES)]
        control = index % 5 in {1, 4}
        format_name = forms[(index // len(LOCALES)) % len(forms)]
        available = [group for group, leaves in groups.items() if not control or len(leaves) >= 2]
        if not available:
            raise ValueError("The unique caption inventory cannot fill the requested independent groups")
        family = min(available, key=lambda group: (branches[group.split("/")[0]], order(seed, f"{index}|{group}")))
        leaves = groups.pop(family)
        branches[family.split("/")[0]] += 1
        variant = kind_counts[locale, control] % 3
        kind_counts[locale, control] += 1
        yield {
            **authored_case(catalog, leaves, locale, variant, control), "id": f"calibration-train-{index + 1:04d}",
            "format": format_name, "layout": "calibration supplier fixtures", "source": f"synthetic {format_name}",
            "scope_evidence": "calibration-only synthetic training",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    sys.path[:0] = [str(RELEASE), str(SOURCE_TASK / "tools")]
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields
    from runtime.supplier_input import iter_file_products

    catalog = Catalog(ROOT / config["current_catalog"])
    checkpoint = verify_checkpoint(config["adapter"])
    training = read_json(checkpoint / "training.json")["events"]
    trained_groups = {event["group"] for event in training}
    trained_targets = {event["expected"] for event in training if event["expected"]}
    protected = set(read_json(ROOT / config["protection_registry"])["family_ids"])
    for panel in config["excluded_panels"]:
        for row in rows(panel):
            protected.add(row["group"])
            if row["expected"]:
                protected.add(row["expected"].rpartition("/")[0])
    inventory, _, exclusions = expand_inventory(catalog, protected, {}, config["seed"])
    drafts = list(fixtures(catalog, inventory, config))
    rejected = Counter()
    with TemporaryDirectory(dir=FOLDER, prefix="calibration-fixtures-") as temporary:
        normalized = [row for _, row in parse_batch(drafts, catalog, iter_file_products, Path(temporary), rejected)]
    if len(normalized) != len(drafts) or rejected:
        raise ValueError(f"Calibration training files lost catalog evidence: {dict(rejected)}")
    index, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    for row in normalized:
        views = menu_views(index, row, terms, evidence_terms)
        row["menu"] = candidate_menus(row, views, lexical, roles, product_fields)["fused_eight"]
    output = FOLDER / f"{config['id']}.json"
    report = {
        "catalog": catalog.version, "purpose": "confidence_calibration_training", "model_training_eligible": False,
        "catalog_families": len({row["group"] for row in normalized}), "inventory_exclusions": exclusions,
        "protected_families_excluded": len(protected),
        "classifier_training_target_overlap": len(trained_targets & {row["expected"] for row in normalized}),
        "classifier_training_family_overlap": len(trained_groups & {row["group"] for row in normalized}),
        "drafts": persist(output.with_name(output.stem + "-fixtures.jsonl.gz"), drafts),
        "panel": persist(output.with_suffix(".jsonl.gz"), normalized),
        "formats": Counter(row["format"] for row in normalized),
        "languages": Counter(row["fixture_language"] for row in normalized),
        "eligible": sum(bool(row["expected"]) for row in normalized),
        "exact_offered": sum(row["expected"] in row["menu"] for row in normalized),
        "seconds": monotonic() - started,
    }
    write_json(output, report)
    update_current(phase="Froze fresh confidence-training groups outside all catalog evaluation splits",
                   hill_metrics={"calibration families": report["catalog_families"], "expected paths offered":
                                 report["exact_offered"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
