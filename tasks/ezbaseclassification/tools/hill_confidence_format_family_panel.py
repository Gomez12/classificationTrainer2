"""Freeze exact supplier IDs across original and independently parsed file formats."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
from pathlib import Path
import re
from time import monotonic

from breadth_datasets import order
from breadth_retrieval import WeightedIndex
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from tasks.ezbaseclassification.deliverables.Cliscript.classify import iter_file_products, load_reference, terms
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, PROGRESS, update_current

from runtime.retrieval import ProductSearch, evidence_terms
from runtime.role_retrieval import RoleRetrieval, product_fields


def inventory(source, stop):
    path = ROOT / source["path"]
    by_id, totals = defaultdict(list), Counter()
    for product in iter_file_products(path, path.suffix.lower()):
        if monotonic() >= stop:
            raise TimeoutError("The original supplier formats could not be read within the run")
        totals["rows"] += 1
        totals["has_id"] += product.product_id is not None
        if product.product_id and not product.reason and product.evidence:
            by_id[product.product_id].append(product)
    totals["duplicate_ids"] = sum(len(records) > 1 for records in by_id.values())
    return {identity: products[0] for identity, products in by_id.items() if len(products) == 1}, totals


def source_signature(product):
    title, description, _ = product_fields(product.evidence)
    return literal(title or ""), literal(description or "")


def title_group(name, sku):
    without_id = name.replace(literal(sku), " ")
    words = re.findall(r"[^\W\d_]+", without_id)[:5]
    return " ".join(words)


def select(vendor, sources, limit, seed, anchors):
    common = set.intersection(*(set(products) for products in sources.values()))
    queues = defaultdict(list)
    counts = Counter()
    for sku in common:
        signatures = [source_signature(products[sku]) for products in sources.values()]
        titles = [title for title, _ in signatures]
        group = next((key for title in titles if (key := title_group(title, sku))), "")
        if not group:
            continue
        if len({(products[sku].evidence, products[sku].language) for products in sources.values()}) == 1:
            stratum = "identical evidence"
        elif len(set(signatures)) == 1:
            stratum = "same title and description"
        elif len(set(titles)) == 1:
            stratum = "same title with different description"
        else:
            stratum = "different title"
        counts[stratum] += 1
        queues[stratum].append((sku, group))
    used_titles = set()
    chosen = []
    for name in sorted(queues):
        entries = sorted(queues[name], key=lambda pair: order(seed, f"{vendor}|{pair[0]}"))
        queues[name] = deque((sku, group) for sku, group in entries if (vendor, sku) not in anchors)
        for sku, group in entries:
            if (vendor, sku) in anchors and group not in used_titles and len(chosen) < limit:
                chosen.append((sku, group, name))
                used_titles.add(group)
    active = deque(sorted(queues))
    while active and len(chosen) < limit:
        stratum = active.popleft()
        options = queues[stratum]
        while options:
            sku, group = options.popleft()
            if group not in used_titles:
                chosen.append((sku, group, stratum))
                used_titles.add(group)
                break
        if options:
            active.append(stratum)
    return chosen, len(common), counts


def freeze(config, catalog, stop):
    anchors = {(anchor["vendor"], anchor["product_id"]): anchor for anchor in config.get("anchors", ())}
    reviewed = {row["id"]: row for descriptor in config.get("reviewed_panels", ()) for row in rows(descriptor)}
    weighted, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    result, totals = [], {}
    for vendor, source_config in config["suppliers"].items():
        archives, footprints = {}, {}
        for format_name, source in source_config.items():
            archives[format_name], footprints[format_name] = inventory(source, stop)
        selected, shared, strata = select(vendor, archives, config["groups_per_supplier"], config["seed"], anchors)
        if not selected:
            raise ValueError(f"No exact same-source identities are shared for {vendor}")
        totals[vendor] = {"sources": footprints, "shared_unique_ids": shared, "titles_and_evidence": strata,
                          "selected_groups": Counter(stratum for _, _, stratum in selected)}
        for identity, type_title, stratum in selected:
            anchor = anchors.get((vendor, identity))
            source_record = reviewed[anchor["review_id"]] if anchor else {}
            group = sha256(f"{vendor}|{identity}".encode()).hexdigest()
            if source_record and source_record["product_id"] != identity:
                raise ValueError("An independently reviewed identity refers to another article")
            for name, records in archives.items():
                product = records[identity]
                source = source_config[name]["path"]
                row = {**vars(product), "source_path": source, "id": f"format-{group[:24]}-{name}", "group": group,
                       "language": product.language, "fixture_language": product.language, "format": name,
                       "kind": "same_supplier_identity", "expected": source_record.get("expected"),
                       "forbidden_reference": source_record.get("forbidden_reference"),
                       "label_status": "verified" if source_record else "unadjudicated",
                       "supplier": vendor, "title_group": type_title, "format_relation": stratum,
                       "source_sha256": config["inputs"][source], "reference_id": anchor["review_id"] if anchor else None}
                views = menu_views(weighted, row, terms, evidence_terms)
                row["menu"] = candidate_menus(row, views, lexical, roles, product_fields)["fused_eight"]
                result.append(row)
    return result, totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=27)
    catalog = load_reference("cpu")[2]
    frozen, totals = freeze(config, catalog, stop)
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"catalog": catalog.version, "suppliers": totals,
                        "records": len(frozen), "groups": len({row["group"] for row in frozen}),
                        "known_targets": sum(bool(row["expected"] or row["forbidden_reference"]) for row in frozen),
                        "panel": persist(output.with_suffix(".jsonl.gz"), frozen), "training_eligible": False,
                        "new_model_forwards": 0, "seconds": monotonic() - started})
    update_current(phase="Froze the same supplier articles across multiple native export formats",
                   hill_metrics={"registered format views": len(frozen)}, device="cpu",
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
