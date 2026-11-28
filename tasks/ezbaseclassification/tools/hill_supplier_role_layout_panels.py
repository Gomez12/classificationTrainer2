"""Freeze catalog-verified sold-item and unselected variants in supplier file layouts."""

import argparse
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
import sys
from time import monotonic

from breadth_datasets import order
from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_downloaded_layout_golden import SERIAL_FORMATS, feasible, inventory, observations
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


TEMPLATES = {
    "nl-NL": ("Ter vergelijking, apart besteld: {}. Geleverd artikel: {}.",
              "Vergelijkingsmodel: {}. Alleen de genoemde artikelnaam wordt verkocht.",
              "Bestelregel en geleverde uitvoering: {}.",
              "Leverbare uitvoeringen: {} / {}. Geen uitvoering gekozen.",
              "Assortiment op aanvraag"),
    "en": ("Separate reference variant: {}. Supplied unit: {}.",
           "Related model: {}. Supply is limited to the named item.",
           "Ordered and stated supplied variant: {}.",
           "Available versions: {} / {}. Ordered version unspecified.",
           "Stock assortment"),
    "de": ("Referenz, getrennt bestellt: {}. Geliefert wird: {}.",
           "Vergleichsmodell: {}. Geliefert wird nur der genannte Artikel.",
           "Bestellt und geliefert: {}.",
           "Lieferbare Varianten: {} / {}. Keine Auswahl.",
           "Sortiment auf Anfrage"),
    "fr": ("Référence commandée séparément : {}. Article livré : {}.",
           "Modèle de référence : {}. Seul l'article nommé est vendu.",
           "Variante commandée et déclarée livrée : {}.",
           "Versions disponibles : {} / {}. Choix non indiqué.",
           "Assortiment sur demande"),
}
KINDS = ("detail specifies supplied variant", "named item with comparison variant",
         "incompatible title and supplied variant", "unselected assortment")


def facts(catalog, first, second, locale, format_name, kind):
    target, peer = (catalog.labels(path, locale)[-1] for path in (first, second))
    reference, comparison, conflict, unselected, stock = TEMPLATES[locale]
    if format_name == "datanorm-4":
        texts = ((stock, f"Lieferung: {target}"), (target, f"Vergleich: {peer}"),
                 (target, f"Geliefert: {peer}"), (stock, f"{target} / {peer}"))
    else:
        group = catalog.labels(first, locale)[-2]
        title = group if feasible(group, format_name) else stock
        texts = ((title, reference.format(peer, target)), (target, comparison.format(peer)),
                 (target, conflict.format(peer)), (title, unselected.format(target, peer)))
    return texts[kind]


def candidates(catalog, groups, captions, occupied, locale, format_name, seed):
    for group, leaves in groups.items():
        if group in occupied:
            continue
        labels = [(path, catalog.nodes[path].get(locale)) for path in leaves]
        usable = [path for path, label in labels if feasible(label, format_name) and
                  captions[locale, literal(label)] == 1]
        usable.sort(key=lambda path: order(seed, f"{locale}|{format_name}|{path}"))
        if len(usable) >= 2:
            yield group, usable[:2]


def fixture_rows(catalog, available, captions, occupied, quotas, split, seed):
    branches = Counter()
    for format_name, locale, exact, reviews in quotas:
        if format_name not in SERIAL_FORMATS or (format_name == "datanorm-4" and locale != "de"):
            raise ValueError("Invalid source layout or declared language")
        pool = dict(candidates(catalog, available, captions, occupied, locale, format_name, seed))
        for index in range(exact + reviews):
            positive = index < exact
            kind = (0 if positive else 2) + index % 2
            options = []
            for group, (first, second) in pool.items():
                name, description = facts(catalog, first, second, locale, format_name, kind)
                if feasible(name, format_name) and feasible(description, format_name):
                    options.append((group, first, second, name, description))
            if not options:
                raise ValueError(f"Insufficient unused catalog families for {split}/{format_name}/{locale}/{KINDS[kind]}")
            group, first, second, name, description = min(options, key=lambda item: (
                branches[item[0].split("/")[0]], order(seed, f"{split}|{format_name}|{locale}|{index}|{item[0]}")))
            occupied.add(group)
            del pool[group]
            branches[group.split("/")[0]] += 1
            yield {"id": f"source-role-{split}-{len(occupied):04d}", "group": group,
                   "format": format_name, "fixture_language": locale,
                   "name": name, "description": description, "expected": first if positive else None,
                   "scope_evidence": KINDS[kind], "possible_leaves": [first, second] if not positive else [],
                   "contrast": second}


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
    from tasks.ezbaseclassification.deliverables.agenttrained.runtime.downloaded_supplier import records_for

    catalog = Catalog(ROOT / config["current_catalog"])
    weights, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    checkpoint = verify_checkpoint(config["adapter"])
    fitted = {event["group"] for event in read_json(checkpoint / "training.json")["events"]}
    guard = read_json(ROOT / config["protected_families"])
    protected = set(guard["family_ids"])
    if protected & fitted:
        raise ValueError("Previously fitted catalog families overlap the protected registry")
    occupied = {row["group"] for row in chain.from_iterable(normalized_rows(panel) for panel in config["exclude_panels"])}
    occupied.update(config.get("excluded_groups", ()))
    groups, captions = inventory(catalog)
    available = {key: leaves for key, leaves in groups.items() if key in protected - fitted}
    initial_exclusions = len(occupied)

    def options(article):
        row = {"evidence": article.evidence, "language": article.language}
        return candidate_menus(row, menu_views(weights, row, terms, evidence_terms), lexical, roles,
                               product_fields)["fused_eight"]

    panels = {}
    for split, quotas in config["layout_quotas"].items():
        planned = list(fixture_rows(catalog, available, captions, occupied, quotas, split, config["seed"]))
        folder = FOLDER / f"{config['id']}-{split}-fixtures"
        folder.mkdir()
        rows = list(observations(planned, folder, catalog, records_for, options))
        verify_panel_exposure({row["id"]: row for row in rows}, checkpoint)
        metrics = Counter()
        for row in rows:
            metrics["records"] += 1
            metrics[row["scope_evidence"]] += 1
            metrics["eligible"] += bool(row["expected"])
            metrics["exact option offered"] += bool(row["expected"] and row["expected"] in row["menu"])
        panels[split] = {"panel": persist(FOLDER / f"{config['id']}-{split}.jsonl.gz", rows),
                         "metrics": metrics, "formats": Counter(row["format"] for row in rows),
                         "languages": Counter(row["fixture_language"] for row in rows),
                         "source_files": [{"path": file.relative_to(ROOT).as_posix(), "sha256": digest(file)}
                                          for file in sorted(folder.iterdir())]}
    report = FOLDER / f"{config['id']}.json"
    write_json(report, {"catalog": catalog.version, "panels": panels, "training_eligible": False,
                        "excluded_earlier_families": initial_exclusions, "seconds": monotonic() - started})
    size = sum(panel["panel"]["records"] for panel in panels.values())
    update_current(phase=f"Froze {size} distinct supplier-role Golden Synthetic families",
                   hill_metrics={key: value["metrics"]["exact option offered"] for key, value in panels.items()},
                   device="cpu", provenance={"path": report.relative_to(ROOT).as_posix(), "sha256": digest(report)})


if __name__ == "__main__":
    main()
