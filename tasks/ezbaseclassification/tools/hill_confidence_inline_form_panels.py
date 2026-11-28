"""Freeze separate calibration and confirmation articles for pasted supplier text."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from time import monotonic

from breadth_datasets import LOCALES, WORDS, order
from breadth_retrieval import WeightedIndex
from catalog_coverage import CatalogPaths
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import FIELDS, literal
from teacher import FOLDER, RELEASE, update_current


ORDER_TEXT = {
    "nl-NL": ("Artikel uit actuele levering", "Leverbaar per stuk.", "Welke uitvoering is besteld, staat niet vast."),
    "fr": ("Article au bordereau", "Conditionnement à l'unité.", "La version choisie n'est pas indiquée."),
    "en": ("Article from the supplier's delivery sheet", "Pack contains one item.", "The selected variant is missing."),
    "de": ("Artikel aus der Bestellliste", "Verpackungseinheit ein Stück.", "Die gewählte Ausführung fehlt."),
}


def form_text(catalog, paths, locale, first, second, mode):
    branch, section, family, item = paths.paths[first][locale]
    other = catalog.nodes[second][locale] if second else None
    assortment_name, order_name, _ = FIELDS[locale]
    supplied, _, group, _, _, _, _, _, excluded = WORDS[locale]
    title, sale, missing = ORDER_TEXT[locale]
    assortment = f"{assortment_name}: {branch} / {section} / {family}"
    body = {
        0: f"{title} {sale} {supplied}: {item} {group}: {family} {assortment}",
        1: f"{sale} {item} {group}: {family} {assortment}",
        2: f"{item}. {sale}",
        3: f"{item}. {excluded}: {other}. {assortment}",
        4: f"{family}. {missing} Variant A: {item} Variant B: {other} {assortment}",
        5: f"{family} {supplied}: {item} {order_name}: {other} {assortment}",
    }
    return body[mode]


def build(catalog, paths, families, captions, config, split, parse, retrieve):
    rows_out, payload, branches = [], [], Counter()
    available = set(families)
    expected_count = config["counts"][split]
    seed = f"{config['seed']}|{split}"
    for position in range(expected_count):
        locale = LOCALES[position % len(LOCALES)]
        mode = (position // len(LOCALES)) % 6
        need_peer = mode in (3, 4, 5)
        chooser = sorted(available, key=lambda family: (branches[family.split("/")[0]],
                                                       order(seed, f"{position}|{family}")))
        chosen = None
        for candidate in chooser:
            leaves = sorted(families[candidate], key=lambda leaf: order(seed, f"{position}|{leaf}"))
            first = leaves[0]
            first_name = catalog.nodes[first][locale]
            if mode == 2 and captions[locale, literal(first_name)] > 1:
                continue
            second = next((leaf for leaf in leaves[1:] if catalog.nodes[leaf][locale] != first_name), None)
            if need_peer and not second:
                continue
            text = form_text(catalog, paths, locale, first, second, mode)
            if len(" ".join(text.split())) > 480:
                continue
            chosen = candidate, first, second, text
            break
        if chosen is None:
            raise ValueError(f"Insufficient independent, intact form articles for {split}")
        family, first, second, text = chosen
        available.remove(family)
        branches[family.split("/")[0]] += 1
        positive = mode < 4
        identifier = f"confidence-form-{split}-{position + 1:04d}"
        raw = {"ProductId": identifier, "Description": text}
        product, = parse(json.dumps(raw, ensure_ascii=False).encode(), "article.json", ".json")
        labels = (first,) if positive else (first, second)
        if (product.reason or product.product_id != identifier or
                any(literal(catalog.nodes[leaf][locale]) not in literal(product.evidence) for leaf in labels)):
            raise ValueError("Form input lost a supplied article or alternative")
        row = {"id": identifier, "product_id": identifier, "source": "article.json", "group": family,
               "format": "webtest-form-json", "kind": "exact" if positive else "review",
               "language": product.language, "fixture_language": locale, "evidence": product.evidence,
               "expected": first if positive else None, "scope_evidence": f"inline supplier text mode {mode}",
               "possible_leaves": [] if positive else [first, second]}
        row["menu"] = retrieve(row)
        rows_out.append(row)
        payload.append({"id": identifier, **raw})
    return rows_out, payload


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
    protection = set(read_json(ROOT / config["protection_registry"])["family_ids"])
    previously_used = set()
    for descriptor in config["excluded_panels"]:
        for row in rows(descriptor):
            previously_used.add(row["group"])
            if row["expected"]:
                previously_used.add(row["expected"].rpartition("/")[0])
    paths = CatalogPaths(catalog)
    captions = Counter((tag, literal(label)) for leaf in catalog.leaves for tag, label in catalog.nodes[leaf].items())
    families = defaultdict(list)
    for leaf in catalog.leaves:
        family = leaf.rpartition("/")[0]
        if family not in previously_used and all(paths.candidates({tag: paths.paths[leaf][tag]}) == {leaf} for tag in LOCALES):
            families[family].append(leaf)
    index, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")

    def retrieve(row):
        views = menu_views(index, row, terms, evidence_terms)
        return candidate_menus(row, views, lexical, roles, product_fields)["fused_eight"]

    checkpoint = verify_checkpoint(config["adapter"])
    trained = {event["group"] for event in read_json(checkpoint / "training.json")["events"]}
    splits = {
        "train": {group: leaves for group, leaves in families.items() if group not in protection},
        "confirmation": {group: leaves for group, leaves in families.items() if group in protection - trained},
    }
    output = FOLDER / f"{config['id']}.json"
    report = {"catalog": catalog.version, "splits": {}}
    for split, available in splits.items():
        cases, inputs = build(catalog, paths, available, captions, config, split, safe_parse, retrieve)
        if split == "confirmation":
            verify_panel_exposure({row["id"]: row for row in cases}, checkpoint)
        report["splits"][split] = {
            "panel": persist(output.with_name(f"{output.stem}-{split}.jsonl.gz"), cases),
            "inputs": persist(output.with_name(f"{output.stem}-{split}-inputs.jsonl.gz"), inputs),
            "calibration_training_eligible": split == "train", "classifier_training_eligible": False,
            "groups": len({row["group"] for row in cases}), "exact": sum(bool(row["expected"]) for row in cases),
            "offered": sum(row["expected"] in row["menu"] for row in cases),
            "languages": Counter(row["fixture_language"] for row in cases),
        }
    report["seconds"] = monotonic() - started
    write_json(output, report)
    update_current(phase="Froze separate training and confirmation groups for pasted supplier details",
                   hill_metrics={split: data["groups"] for split, data in report["splits"].items()},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
