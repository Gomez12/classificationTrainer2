"""Freeze an independent real-supplier panel from already verified evidence."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

from breadth_datasets import order
from breadth_retrieval import WeightedIndex
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import aliases, rows
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from teacher import FOLDER, RELEASE, update_current
from training_evidence_identity import training_evidence_key


def independent_identity(row):
    yield from aliases(row)
    if row.get("source_product_id"):
        yield "product", row["source_product_id"].casefold().strip()
    yield "evidence", training_evidence_key(row)


def unchanged_leaf(leaf, earlier, current):
    if leaf is None:
        return True
    parts = leaf.split("/")
    return all(earlier.nodes.get(node) == current.nodes.get(node) and node in current.nodes
               for level in range(1, 5) if (node := "/".join(parts[:level])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    catalogs = {catalog.version: catalog}
    catalogs.update({name: Catalog(ROOT / path) for name, path in config["historical_catalogs"].items()})
    indexes, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    occupied = {key for descriptor in config["excluded_panels"]
                for row in rows(descriptor) for key in independent_identity(row)}
    cases, sources, excluded = [], Counter(), Counter()
    for path in config["manifests"]:
        manifest = read_json(ROOT / path)
        earlier = catalogs[manifest.get("catalog") or manifest.get("pinned_catalog")]
        if manifest["training_eligible"]:
            raise ValueError("An evaluation group was previously admitted for fitting")
        name = manifest["id"]
        candidates = rows(manifest.get("evidence") or manifest["panel"])
        for row in sorted(candidates, key=lambda value: order(config["seed"], value["id"])):
            keys = set(independent_identity(row))
            if keys & occupied:
                excluded["overlapping group or source evidence"] += 1
                continue
            if not unchanged_leaf(row["expected"], earlier, catalog):
                excluded["changed catalog path"] += 1
                continue
            product = row.get("product_id") or row.get("source_product_id") or row["id"]
            views = menu_views(indexes, row, terms, evidence_terms)
            cases.append({
                **row, "product_id": product, "archive_source": name,
                "location": row.get("location") or row.get("source_locator") or row["id"],
                "menu": candidate_menus(row, views, lexical, roles, product_fields)["fused_eight"],
            })
            occupied.update(keys)
            sources[name] += 1
    output = FOLDER / f"{config['id']}.json"
    report = {
        "catalog": catalog.version, "purpose": "protected calibration confirmation",
        "panel": persist(output.with_suffix(".jsonl.gz"), cases), "suppliers": sources,
        "groups": len({row["group"] for row in cases}), "excluded": excluded,
        "formats": Counter(row["format"] for row in cases), "languages": Counter(row["language"] for row in cases),
        "eligible": sum(bool(row["expected"]) for row in cases),
        "exact_offered": sum(row["expected"] in row["menu"] for row in cases),
        "seconds": monotonic() - started,
    }
    write_json(output, report)
    update_current(phase="Froze independent real supplier groups outside calibration fitting and initial confirmation",
                   hill_metrics={"real confirmation groups": report["groups"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
