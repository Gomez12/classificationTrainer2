"""Freeze catalog-caption collisions with or without evidence for the product family."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from breadth_datasets import LOCALES, folding, order
from breadth_retrieval import WeightedIndex
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_scale import parse_batch
from hill_confidence_fit import rows
from hill_department_collision_panel import family
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from teacher import FOLDER, RELEASE, SOURCE_TASK, update_current


FORMATS = ("supplier-tsv", "supplier-xlsx", "webshop-xml", "webshop-zip-xml", "flat-json")
PHRASES = {
    "nl-NL": ("Uit de productlijn {}. Dit artikel wordt per stuk geleverd.",
              "Vervangend artikel voor het opgegeven model. Levering per stuk.",
              "Artikel op voorraad. Afzonderlijke stuklevering.", "Geschikt voor modellen"),
    "en": ("From the {} product range. This is supplied as one unit.",
           "Replacement for the listed model. Supplied individually.",
           "Stock item available for individual order.", "Compatible models"),
    "de": ("Aus der Produktgruppe {}. Dieser Artikel wird einzeln geliefert.",
           "Ersatzartikel für das angegebene Modell. Einzeln geliefert.",
           "Lagerartikel, einzeln bestellbar.", "Geeignet für Modell"),
    "fr": ("De la gamme {}. Cet article est fourni à l'unité.",
           "Pièce de remplacement pour le modèle indiqué. Livrée à l'unité.",
           "Article disponible en stock, vendu à l'unité.", "Modèles compatibles"),
}


def choose_pair(catalog, language, variants, eligible, used):
    available = [leaf for leaf in variants if family(leaf) in eligible and family(leaf) not in used]
    parent_counts = Counter(folding(catalog.nodes[family(leaf)][language]) for leaf in variants)
    for target in available:
        target_family = family(target)
        name = folding(catalog.nodes[target_family][language])
        caption = folding(catalog.nodes[target][language])
        if name == caption or parent_counts[name] != 1:
            continue
        for rival in available:
            if section(rival) != section(target):
                return target, rival
    return None


def section(leaf):
    return leaf.rsplit("/", 2)[0]


def collision_pools(catalog):
    buckets = {locale: defaultdict(list) for locale in LOCALES}
    for leaf in catalog.leaves:
        for locale, names in catalog.nodes[leaf].items():
            if locale in buckets and all(catalog.labels(leaf, locale)):
                buckets[locale][folding(names)].append(leaf)
    return {
        locale: [(caption, variants) for caption, variants in tracked.items()
                 if caption and len({section(leaf) for leaf in variants}) > 1]
        for locale, tracked in buckets.items()
    }


def select(catalog, candidates, split, eligible, used, used_captions, per_language, seed):
    locale_queues = {
        language: sorted(candidates[language], key=lambda item: order(seed, f"{split}|{language}|{item[0]}"))
        for language in LOCALES
    }
    drafted = []
    for position in range(per_language):
        for index, language in enumerate(LOCALES):
            for _, variants in locale_queues[language]:
                label = folding(catalog.nodes[variants[0]][language])
                if label in used_captions:
                    continue
                pair = choose_pair(catalog, language, variants, eligible, used)
                if pair is not None:
                    target, rival = pair
                    used.update((family(target), family(rival)))
                    used_captions.add(label)
                    drafted.append(author(catalog, target, rival, split, language, position, index))
                    break
    return drafted


def author(catalog, target, rival, split, language, position, index):
    caption = catalog.nodes[target][language]
    group = family(target)
    parent = catalog.nodes[group][language]
    supported, code_only, stocking, host = PHRASES[language]
    mode = position % 3
    description = supported.format(parent) if mode == 0 else code_only if mode == 1 else stocking
    keys = {host: f"XR-{order(61129, target).hex()[:10].upper()}"} if mode == 1 else {}
    return {
        "id": f"confidence-family-context-{split}-{language}-{position + 1:03d}",
        "group": group, "contrast_group": family(rival), "language": language,
        "format": FORMATS[(position + index) % len(FORMATS)], "layout": "supplier caption context",
        "source": "catalog-grounded synthetic supplier layout",
        "expected": target if mode == 0 else None,
        "possible_leaves": [target, rival] if mode else [],
        "kind": "verified_exact" if mode == 0 else "verified_review",
        "rationale": "The named product family distinguishes the shared item caption." if mode == 0 else
                     "The shared caption identifies separate branches and the order omits the product family.",
        "scope_evidence": ("named product family", "host model code only", "stock caption only")[mode],
        "input": {"name": caption, "description": description, "attributes": keys},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    began = monotonic()
    sys.path[:0] = [str(RELEASE), str(SOURCE_TASK / "tools")]
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields
    from runtime.supplier_input import iter_file_products

    catalog = Catalog(ROOT / config["current_catalog"])
    checkpoint = verify_checkpoint(config["adapter"])
    fitted = {item["group"] for item in read_json(checkpoint / "training.json")["events"]}
    registry = set(read_json(ROOT / config["protection_registry"])["family_ids"])
    all_families = {family(path) for path in catalog.leaves}
    used = {value for panel in config["excluded_panels"] for row in rows(panel)
            for value in (row["group"], row.get("contrast_group"), family(row["expected"]) if row["expected"] else None)
            if value}
    original_used = set(used)
    caption_groups = collision_pools(catalog)
    weight, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    reports, captions, codes = {}, set(), set()
    for split, quota in config["panels"].items():
        eligible = all_families - registry if split == "calibration" else registry - fitted
        authored = select(catalog, caption_groups, split, eligible, used, captions, quota, config["seed"])
        new_codes = [value for row in authored for value in row["input"]["attributes"].values()]
        if len(set(new_codes)) != len(new_codes) or codes.intersection(new_codes):
            raise ValueError("A synthetic host code is shared between unrelated article families")
        codes.update(new_codes)
        rejected, normalized = Counter(), []
        with TemporaryDirectory(dir=FOLDER, prefix=f"family-context-{split}-") as temporary:
            for raw, record in parse_batch(authored, catalog, iter_file_products, Path(temporary), rejected):
                evidence = folding(record["evidence"])
                if folding(raw["input"]["description"]) not in evidence:
                    raise ValueError("The normalization lost the contextual description")
                if any(folding(value) not in evidence for value in raw["input"]["attributes"].values()):
                    raise ValueError("The normalization lost the explicit compatibility code")
                views = menu_views(weight, record, terms, evidence_terms)
                record["menu"] = candidate_menus(record, views, lexical, roles, product_fields)["fused_eight"]
                record["contrast_group"] = raw["contrast_group"]
                normalized.append(record)
        if len(normalized) != len(authored) or rejected:
            raise ValueError(f"Supplier round trip lost a caption or expected role: {rejected}")
        if split != "calibration":
            verify_panel_exposure({row["id"]: row for row in normalized}, checkpoint)
        if len(normalized) < 12 or any(not row["menu"] for row in normalized):
            raise ValueError(f"The independent {split} panel is not usable")
        groups = {value for row in normalized for value in (row["group"], row["contrast_group"])}
        reports[split] = {
            "panel": persist(FOLDER / f"{config['id']}-{split}.jsonl.gz", normalized),
            "inputs": persist(FOLDER / f"{config['id']}-{split}-inputs.jsonl.gz", authored),
            "formats": Counter(row["format"] for row in normalized),
            "languages": Counter(row["fixture_language"] for row in normalized),
            "outcome_roles": Counter(row["scope_evidence"] for row in normalized),
            "families": len(groups), "target_cases": quota * len(LOCALES),
            "eligible": sum(bool(row["expected"]) for row in normalized),
            "exact_offered": sum(row["expected"] in row["menu"] for row in normalized),
            "classifier_training_eligible": False, "calibration_training_eligible": split == "calibration",
        }
    output = FOLDER / f"{config['id']}.json"
    report = {
        "catalog": catalog.version, "panels": reports, "groups_excluded": len(original_used),
        "fresh_contrast_families": len(used - original_used), "distinct_host_codes": len(codes),
        "seconds": monotonic() - began,
    }
    write_json(output, report)
    update_current(phase="Froze distinct shared-caption calibration and confirmation families",
                   hill_metrics={split: entry["families"] for split, entry in reports.items()},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
