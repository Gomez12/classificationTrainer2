"""Corroborate article identity using observed DATANORM B records and BMEcat GTINs."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from hill_reconcile_assortment_descriptions import bme_source, gtin
from teacher import FOLDER, RELEASE, update_current


def supplements(path):
    rows = defaultdict(list)
    counts = Counter()
    with path.open(encoding="cp850", newline="") as source:
        for number, line in enumerate(source, 1):
            kind, _, rest = line.rstrip("\r\n").partition(";")
            if number == 1:
                if not kind.startswith("V"):
                    raise ValueError("DATANORM article data is missing its expected preamble")
                continue
            counts[f"record type {kind}"] += 1
            if kind != "B":
                continue
            fields = rest.split(";")
            if len(fields) < 7 or not fields[1].strip():
                counts["malformed supplements"] += 1
                continue
            operation, identity, match_code, alternate, _, _, code, *_ = fields
            if operation not in {"N", "A"}:
                counts["non-current supplements"] += 1
                continue
            values = {"line": number, "match_code": match_code.strip(), "alternate_id": alternate.strip(),
                      "gtin": gtin(code), "raw_gtin": code.strip()}
            rows[identity.strip()].append(values)
    counts["distinct supplemented IDs"] = len(rows)
    counts["repeated supplemented IDs"] = sum(len(records) > 1 for records in rows.values())
    return rows, counts


def compare(editions, bme, master_groups):
    counts = Counter()
    aliases = defaultdict(set)
    cases = []
    for key in sorted(set().union(*(scope.keys() for scope in editions.values()))):
        if key not in master_groups:
            counts["supplements outside cross-format master inventory"] += 1
            continue
        observed = {name: scope.get(key, ()) for name, scope in editions.items()}
        if any(len(items) != 1 for items in observed.values()):
            counts["supplements without a unique row in each edition"] += 1
            continue
        records = [items[0] for items in observed.values()]
        fields = ("match_code", "alternate_id", "gtin", "raw_gtin")
        if any(any(row[field] != records[0][field] for field in fields) for row in records[1:]):
            counts["cross-edition supplement conflicts"] += 1
            continue
        counts["matching unique supplements"] += 1
        record = records[0]
        if alternative := record["alternate_id"]:
            aliases[alternative].add(key)
            counts["article has a recorded alternative identifier"] += 1
        if code := record["gtin"]:
            bme_codes = bme.get(key, set())
            if bme_codes == {code}:
                counts["same valid GTIN in source catalog"] += 1
                status = "matching source GTIN"
            elif len(bme_codes) == 1:
                counts["different source GTIN"] += 1
                status = "different source GTIN"
            else:
                counts["no unique catalog GTIN"] += 1
                status = "source GTIN unresolved"
        else:
            status = "invalid DATANORM GTIN" if record["raw_gtin"] else "missing DATANORM GTIN"
            counts[status] += 1
        cases.append({"product_id": key, **{field: record[field] for field in fields},
                      "source_rows": {name: items[0]["line"] for name, items in observed.items()},
                      "GTIN_status": status})
    repeated = {alias: sorted(keys) for alias, keys in aliases.items() if len(keys) > 1}
    return cases, counts, repeated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from breadth_retrieval import normalized_rows
    from tasks.ezbaseclassification.deliverables.agenttrained.runtime import downloaded_supplier

    bme = {}
    for product, codes, manufacturer_matches in bme_source(ROOT / config["bmecat"], downloaded_supplier):
        if product.product_id in bme:
            raise ValueError("Repeated article identity in the BMEcat comparison")
        bme[product.product_id] = codes if manufacturer_matches else set()
    catalog_groups = {row["product_id"] for row in normalized_rows(config["matched_records"])}
    if not catalog_groups <= bme.keys():
        raise ValueError("The supplier catalog no longer contains the registered joined identities")
    collected = {edition: supplements(ROOT / source) for edition, source in config["datanorm"].items()}
    rows, counts, repeated = compare({edition: items[0] for edition, items in collected.items()}, bme, catalog_groups)
    panel = persist(FOLDER / f"{config['id']}.jsonl.gz", rows)
    report = FOLDER / f"{config['id']}.json"
    write_json(report, {"counts": counts, "source_record_types": {key: value[1] for key, value in collected.items()},
                        "alternative_ids_shared_by_multiple_products": len(repeated), "shared_examples": dict(
                            list(sorted(repeated.items()))[:10]), "panel": panel, "training_eligible": False,
                        "layout_reference": config["layout_reference"], "seconds": monotonic() - started})
    update_current(phase=f"Verified article supplements from the two DATANORM export editions",
                   hill_metrics=dict(counts), provenance={"path": report.relative_to(ROOT).as_posix(),
                                                        "sha256": digest(report)}, device="cpu")


if __name__ == "__main__":
    main()
