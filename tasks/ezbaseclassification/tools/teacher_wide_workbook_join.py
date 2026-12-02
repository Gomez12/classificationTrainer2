"""Measure additional supplier evidence from an exact workbook-to-catalog identity join."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_reconcile_assortment_descriptions import bme_source, change_rows, reconcile
from runtime.archives import spreadsheet
from tasks.ezbaseclassification.deliverables.agenttrained.runtime import downloaded_supplier
from teacher_wide_numeric import panel_rows
from teacher_supplier_curriculum import anchor, file_key, init


def source_path(folder, reference):
    hits = [path for path in folder.rglob("*") if path.is_file() and not path.is_symlink()
            and file_key(path.relative_to(folder).as_posix()) == file_key(reference["name"])]
    if len(hits) != 1 or digest(hits[0]) != reference["sha256"]:
        raise ValueError("A workbook join input is missing, ambiguous or changed")
    return hits[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    start = perf_counter()
    folder = ROOT / config["source_root"]
    workbook = source_path(folder, config["workbook"])
    catalog_file = source_path(folder, config["bmecat"])
    catalog = defaultdict(dict)
    counts = Counter()
    for product, identifiers, verified in bme_source(catalog_file, downloaded_supplier):
        counts["bmecat_articles"] += 1
        if not verified or len(identifiers) != 1 or not product.evidence.startswith(("Name: ", "Description: ")):
            continue
        identifier, = identifiers
        matches = catalog[product.product_id]
        previous = matches.setdefault(identifier, product)
        if previous is not None and previous.evidence != product.evidence:
            matches[identifier] = None

    scan, matches, _ = reconcile(change_rows(workbook, spreadsheet, downloaded_supplier.header_key), catalog)
    guards = read_json(ROOT / config["exclusions"])
    families, leaves = set(guards["family_ids"]), set(guards["blocked_leaves"])
    for file in config["previous_panels"]:
        families.update(row["expected"].rsplit("/", 1)[0] for row in panel_rows(ROOT / file) if row["expected"])
    init(ROOT / config["catalog"], families, leaves)
    anchors = {}
    for row in matches:
        evidence = row["catalog_evidence"]
        if (len(evidence) < 72) or not (result := anchor(evidence, "de")):
            continue
        leaf, language, proof = result
        family = leaf.rsplit("/", 1)[0]
        if family in families or leaf in leaves:
            continue
        key = sha256(f"{workbook.name!r}|{row['product_id']}|{row['gtin']}".encode()).hexdigest()
        candidate = {"id": key, "family": family, "source_leaf": leaf, "language": language,
                     "format": "XLSX with BMEcat companion", "source": config["workbook"]["name"],
                     "evidence": evidence, "proof": proof}
        if family not in anchors or len(evidence) > len(anchors[family]["evidence"]):
            anchors[family] = candidate

    output = ROOT / config["output"]
    write_json(output, {"counts": counts + scan, "distinct_joined_articles": len(matches),
                        "candidates": sorted(anchors.values(), key=lambda row: row["id"]),
                        "eligible_anchor_families": len(anchors), "training_eligible": False,
                        "label_scope": "Provisional literal anchors on source evidence joined with verified ABB SKU and current GTIN.",
                        "seconds": perf_counter() - start})


if __name__ == "__main__":
    main()
