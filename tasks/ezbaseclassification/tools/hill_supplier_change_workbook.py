"""Audit an assortment-change workbook against same-ID, same-GTIN product evidence."""

import argparse
from collections import Counter, defaultdict, deque
from contextlib import closing
from hashlib import sha256
from itertools import islice
from pathlib import Path
import re
from time import monotonic

from breadth_datasets import order
from breadth_retrieval import WeightedIndex
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import CaptionIndex
from hill_confidence_fit import rows
from hill_confidence_format_family_panel import source_signature, title_group
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from hill_reconcile_assortment_descriptions import bme_source, gtin as verified_gtin
from tasks.ezbaseclassification.deliverables.Cliscript.classify import iter_file_products, load_reference, terms
from tasks.ezbaseclassification.deliverables.agenttrained.runtime import downloaded_supplier
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.change_workbook import (
    CHANGE_COLUMNS, compact_model_identifier,
)
from teacher import FOLDER, PROGRESS, update_current

from runtime.archives import spreadsheet
from runtime.retrieval import ProductSearch, evidence_terms
from runtime.role_retrieval import RoleRetrieval, product_fields


def confirmed_source(path, stop):
    records = defaultdict(list)
    with closing(bme_source(path, downloaded_supplier)) as articles:
        for article, codes, matches_manufacturer_id in articles:
            if monotonic() >= stop:
                raise TimeoutError("The BMEcat trade-ID audit exceeded its bound")
            if article.product_id:
                records[article.product_id].append((article, codes, matches_manufacturer_id))
    return {sku: entries[0][:2] for sku, entries in records.items() if len(entries) == 1 and entries[0][2]}


def change_rows(path):
    with closing(spreadsheet(path.read_bytes())) as sheets:
        for sheet, source in sheets:
            items = enumerate(source, 1)
            for ordinal, cells in islice(items, 15):
                header = [downloaded_supplier.header_key(cell) for cell in cells]
                if CHANGE_COLUMNS.issubset(header):
                    break
            else:
                raise ValueError(f"The registered sheet does not contain the expected change fields: {sheet}")
            for ordinal, cells in items:
                values = {key: cell for key, cell in zip(header, cells) if key in CHANGE_COLUMNS}
                if values.get("bestellnummer"):
                    yield sheet, ordinal, values


def candidates(config, source, captions, stop):
    workbook = ROOT / config["workbook"]["path"]
    current = {product.location: product for product in iter_file_products(workbook, ".xlsx")}
    excluded = {row.get("product_id") for descriptor in config["exclude"] for row in rows(descriptor)}
    counts, statuses, brands, sheets, matched_by_sheet = Counter(), Counter(), Counter(), Counter(), Counter()
    choices, pools, matched = defaultdict(list), defaultdict(list), set()
    model_shapes, literal_labels = Counter(), Counter()
    for sheet, ordinal, row in change_rows(workbook):
        if monotonic() >= stop:
            raise TimeoutError("The workbook comparison exceeded its bound")
        brief = current[f"{sheet}:{ordinal}"]
        sku = brief.product_id
        if sku != str(row["bestellnummer"]).strip():
            raise ValueError("The active parser differs from the original workbook order number")
        manufacturer = str(row.get("marke") or "")
        model = str(row.get("typ") or "")
        status = str(row.get("produktstatus") or "")
        code = verified_gtin(row.get("ean"))
        compact = compact_model_identifier(model)
        counts.update({"article_rows": 1, "has_valid_current_gtin": bool(code), "has_model": bool(model),
                       "has_successor": bool(row.get("nachfolger")), "shared_exact_supplier_id": sku in source})
        sheets[sheet] += 1
        statuses[status] += 1
        brands[manufacturer] += 1
        model_shapes[manufacturer, "compact" if compact else "other"] += 1
        if model and captions.match(f"Name: {model}"):
            literal_labels["compact" if compact else "other"] += 1
        if sku not in source or manufacturer not in config["allowed_brands"]:
            continue
        rich, offered_trade_ids = source[sku]
        if not code or not offered_trade_ids:
            counts["shared_id_without_verifiable_gtin"] += 1
            continue
        if code not in offered_trade_ids:
            counts["shared_id_with_gtin_mismatch"] += 1
            continue
        matched.add(sku)
        counts["shared_supplier_id_and_current_gtin"] += 1
        matched_by_sheet[sheet] += 1
        family = title_group(source_signature(rich)[0], sku)
        if family and sku not in excluded and (compact or not config.get("only_compact")):
            descriptive = bool(re.search(r"(?<![\w-])[^\W\d_]{5,}(?![\w-])", model))
            choices[sku].append((sheet, family, brief, row, code, descriptive))
    for sku, entries in choices.items():
        # Keep the newest registered worksheet when the same product appears twice.
        sheet, family, brief, row, gtin, descriptive = entries[0]
        stratum = "model with word" if descriptive else "model code"
        identity = sha256(f"ABB-SUJ|{sku}|{gtin}".encode()).hexdigest()
        pools[(sheet, stratum)].append((order(config["seed"], identity), identity, family, brief, row, gtin))
    queues = {stratum: deque(sorted(pool, key=lambda item: (item[0], item[1]))) for stratum, pool in pools.items()}
    strata = deque(sorted(queues))
    selected, used_families = [], set()
    while strata and len(selected) < config["target"]:
        key = strata.popleft()
        options = queues[key]
        while options:
            _, identity, family, brief, row, gtin = options.popleft()
            if family not in used_families:
                selected.append((key, identity, family, brief, row, gtin))
                used_families.add(family)
                break
        if options:
            strata.append(key)
    counts["distinct_confirmed_products"] = len(matched)
    counts["distinct_new_candidates"] = len(choices)
    return selected, {"counts": counts, "sheets": sheets, "statuses": statuses, "brands": brands,
                      "model_shapes": {f"{brand}: {shape}": n for (brand, shape), n in model_shapes.items()},
                      "literal_model_caption_matches": literal_labels,
                      "matched_by_sheet": matched_by_sheet,
                      "sample_strata": Counter(stratum for (_, stratum), *_ in selected)}


def prepare(config, catalog, rich, selected, stop):
    weighted, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    for (sheet, stratum), identity, family, brief, raw, gtin in selected:
        if monotonic() >= stop:
            raise TimeoutError("The frozen change workbook menus exceeded their bound")
        sku = brief.product_id
        views = {}
        for format_name, product in {"bmecat": rich[sku], "change-workbook": brief}.items():
            row = {**vars(product), "format": format_name,
                   "source_path": config["rich" if format_name == "bmecat" else "workbook"]["path"]}
            row["menu"] = candidate_menus(row, menu_views(weighted, row, terms, evidence_terms),
                                           lexical, roles, product_fields)["fused_eight"]
            views[format_name] = row
        yield {"id": f"change-workbook-{identity[:24]}", "group": identity, "product_id": sku,
               "independent_label": None, "label_reference": None, "label_status": "unreviewed", "views": views,
               "type_group": family, "sheet": sheet, "stratum": stratum, "current_gtin": gtin,
               "brand": raw["marke"], "product_status": raw.get("produktstatus")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=24)
    catalog = load_reference("cpu")[2]
    source = confirmed_source(ROOT / config["rich"]["path"], stop)
    selected, totals = candidates(config, source, CaptionIndex(catalog), stop)
    rich = {sku: article for sku, (article, _) in source.items()}
    frozen = list(prepare(config, catalog, rich, selected, stop))
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"catalog": catalog.version, **totals, "groups": len(frozen),
                        "panel": persist(output.with_suffix(".jsonl.gz"), frozen), "training_eligible": False,
                        "new_model_forwards": 0, "seconds": monotonic() - started})
    update_current(phase="Audited the assortment-change workbook using order number and current GTIN",
                   hill_metrics={"confirmed supplier identities": totals["counts"]["distinct_confirmed_products"],
                                 "unreviewed pairs": len(frozen)}, device="cpu",
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
