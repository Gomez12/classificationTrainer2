"""Prepare unlabeled supplier articles and catalog choices for independent review."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from time import monotonic
from unicodedata import normalize

from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from teacher import FOLDER, INPUT, PROGRESS, RELEASE, update_current


def identity(product_id):
    return normalize("NFC", product_id.strip()).casefold()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, required=True)
    config = read_json(cli.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    index, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    profile = read_json(ROOT / config["profile"])
    fingerprints = read_json(PROGRESS)["input_fingerprints"]
    excluded = {identity(row["product_id"]) for value in config["exclude"]
                for row in rows(value) if row.get("product_id")}
    seen = set(excluded)
    verified_sources, cases = set(), []
    counters = Counter()
    for row in rows_by_preference(profile, config):
        source, product_id = row["file"], row["product_id"]
        if row["reason"] or not product_id or not terms(row["evidence"]):
            counters["unreadable"] += 1
            continue
        group = identity(product_id)
        if group in seen:
            counters["prior or duplicate product ID"] += 1
            continue
        meta = profile["files"][source]
        if source not in verified_sources:
            actual = digest(INPUT / source)
            if meta["sha256"] != actual or actual != fingerprints[f"DirtyInputData/{source}"]:
                raise ValueError(f"Supplier source fingerprint changed: {source}")
            verified_sources.add(source)
        seen.add(group)
        cases.append(prepare(row, meta, index, lexical, roles, terms, evidence_terms, product_fields))
    output = FOLDER / f"{config['id']}.json"
    report = {
        "catalog": catalog.version, "panel": persist(output.with_suffix(".jsonl.gz"), cases),
        "sources": Counter(row["source"] for row in cases),
        "suppliers": Counter(row["supplier_group"] for row in cases),
        "formats": Counter(row["format"] for row in cases),
        "languages": Counter(row["language"] for row in cases),
        "counts": counters, "labels_verified": 0, "seconds": monotonic() - started,
    }
    write_json(output, report)
    update_current(phase="Prepared distinct real supplier articles for source and catalog review",
                   hill_metrics={"source groups to review": len(cases)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


def rows_by_preference(profile, config):
    descriptor = profile["sample"]
    sampled = list(normalized_rows(descriptor))
    if len(sampled) != descriptor["records"]:
        raise ValueError("The profiled supplier sample is incomplete")
    preferred = config["source_preference"]

    def order(row):
        file = row["file"]
        position = next((i for i, fragment in enumerate(preferred) if fragment in file), len(preferred))
        return position, file, row["location"]

    return sorted(sampled, key=order)


def prepare(row, meta, index, lexical, roles, terms, evidence_terms, product_fields):
    source = row["file"]
    label = sha256(f"{row['supplier_group']}|{identity(row['product_id'])}".encode()).hexdigest()
    menus = candidate_menus(row, menu_views(index, row, terms, evidence_terms), lexical, roles, product_fields)
    return {
        **row, "id": f"confidence-supplier-{label[:24]}", "source": source,
        "source_group_sha256": label, "format": meta["format"], "fixture_language": row["language"],
        "source_sha256": meta["sha256"], "menu": menus["fused_eight"],
    }


if __name__ == "__main__":
    main()
