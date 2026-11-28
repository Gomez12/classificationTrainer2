"""Author new calibration-only evidence with supplied items, hierarchies and form inputs."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import monotonic

from breadth_datasets import LOCALES, WORDS, expand_inventory, order
from breadth_retrieval import WeightedIndex
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import FIELDS, literal
from teacher import FOLDER, RELEASE, update_current


FORMS = {
    "nl-NL": (
        "Dit artikel wordt los verkocht en is leverbaar per stuk.",
        "Op deze orderregel kan {} of {} worden geleverd. De gekozen uitvoering staat er niet bij.",
        "Gegeven orderdetail: {}. De titel van het bronbestand luidt echter {}.",
    ),
    "fr": (
        "Cet article est vendu séparément à l'unité, sous la référence indiquée.",
        "La commande peut concerner {} ou {}. La version choisie n'est pas indiquée.",
        "Détail de commande relevé : {}. Le titre dans le fichier indique pourtant {}.",
    ),
    "en": (
        "The item is sold as an individual unit. The code refers to this item.",
        "The order line covers either {} or {}. The selected variant is missing.",
        "The recorded order detail says {}. The source title instead specifies {}.",
    ),
    "de": (
        "Der Artikel ist separat und stückweise erhältlich.",
        "Bestellbar ist {} oder {}. Die gewählte Ausführung fehlt.",
        "Bestelldetail laut Datenfeld: {}. Der Titel in der Quelle nennt dagegen {}.",
    ),
}


def panel(catalog, available, seed, count, parse):
    blocked, branch_counts = set(), Counter()
    for ordinal in range(count):
        tag = LOCALES[ordinal % len(LOCALES)]
        index = ordinal // len(LOCALES)
        typed = index % 2 == 0
        control = index % 5 in {1, 4}
        candidates = [key for key, values in available.items() if key not in blocked and
                      (len(values) >= 2 if control else values)]
        family = min(candidates, key=lambda value: (
            branch_counts[value.split("/")[0]], order(seed, f"{ordinal}|{value}")))
        ordered = sorted(available[family], key=lambda value: order(seed, f"{ordinal}|{value}"))
        leaf = ordered[0]
        branch_counts[family.split("/")[0]] += 1
        blocked.add(family)
        group_name = catalog.nodes[family][tag]
        leaf_name = catalog.nodes[leaf][tag]
        peer = catalog.nodes[ordered[1]][tag] if len(ordered) >= 2 else None
        assorted, ordered_variant, _ = FIELDS[tag]
        supplied = WORDS[tag][0]
        hierarchy = " / ".join(catalog.labels(leaf, tag)[:3])
        direct, ambiguous, conflict = FORMS[tag]
        identifier = f"confidence-context-train-{ordinal + 1:04d}"
        raw = {"ProductId": identifier}
        if typed:
            raw.update(Language=tag, Name=group_name, Description=direct)
            raw[assorted] = hierarchy
            if control and index % 3 == 1:
                raw["Name"] = leaf_name
                raw[supplied] = peer
                raw[ordered_variant] = leaf_name
                raw["Description"] = conflict.format(peer, leaf_name)
            elif control:
                raw["Description"] = ambiguous.format(leaf_name, peer)
            else:
                raw[supplied if index % 4 == 0 else ordered_variant] = leaf_name
        elif control:
            raw["Description"] = f"{group_name}. {ambiguous.format(leaf_name, peer)}"
        elif index % 4 == 1:
            raw["Description"] = f"{leaf_name}. {direct}"
        else:
            raw["Description"] = f"{group_name}. {supplied}: {leaf_name}. {direct}"
        product, = parse(json.dumps(raw, ensure_ascii=False).encode(), "article.json", ".json")
        if (product.reason or product.product_id != identifier or literal(leaf_name) not in literal(product.evidence)
                or control and literal(peer) not in literal(product.evidence)):
            raise ValueError("A calibration fixture lost an exact sold item or a distinct unselected variant")
        yield {
            "id": identifier, "group": family, "language": product.language, "fixture_language": tag,
            "evidence": product.evidence, "expected": None if control else leaf,
            "kind": "verified_review" if control else "verified_exact",
            "format": "typed-supplier-json" if typed else "webtest-form-json",
            "source": "typed synthetic catalogue" if typed else "synthetic manual form",
            "product_id": product.product_id, "possible_leaves": ordered[:2] if control else [],
        }, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.ingest import safe_parse
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    protected = set(read_json(ROOT / config["protection_registry"])["family_ids"])
    for descriptor in config["excluded_panels"]:
        for row in rows(descriptor):
            protected.add(row["group"])
            if row["expected"]:
                protected.add(row["expected"].rpartition("/")[0])
    eligible, _, _ = expand_inventory(catalog, protected, {}, config["seed"])
    available = {group: [leaf for leaf in leaves if all(all(catalog.labels(leaf, tag)) for tag in LOCALES)]
                 for group, leaves in eligible.items()}
    index, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    cases, inputs = [], []
    for row, raw in panel(catalog, available, config["seed"], config["records"], safe_parse):
        views = menu_views(index, row, terms, evidence_terms)
        row["menu"] = candidate_menus(row, views, lexical, roles, product_fields)["fused_eight"]
        cases.append(row)
        inputs.append({"id": row["id"], **raw})
    output = FOLDER / f"{config['id']}.json"
    report = {
        "catalog": catalog.version, "purpose": "confidence_calibration_training",
        "classifier_training_eligible": False, "protected_or_used_families_excluded": len(protected),
        "panel": persist(output.with_suffix(".jsonl.gz"), cases),
        "inputs": persist(output.with_name(output.stem + "-inputs.jsonl.gz"), inputs),
        "groups": len({row["group"] for row in cases}),
        "formats": Counter(row["format"] for row in cases),
        "fixture_languages": Counter(row["fixture_language"] for row in cases),
        "input_languages": Counter(row["language"] for row in cases),
        "eligible": sum(bool(row["expected"]) for row in cases),
        "offered": sum(row["expected"] in row["menu"] for row in cases),
        "seconds": monotonic() - started,
    }
    write_json(output, report)
    update_current(phase="Prepared calibration-only supplied-item hierarchy and single-text cases",
                   hill_metrics={"new calibration groups": len(cases), "offered exact catalogue paths": report["offered"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
