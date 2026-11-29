"""Prepare diverse supplier role examples for review before new model scoring."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
from heapq import heappush, heapreplace
from pathlib import Path
from time import monotonic

from breadth_datasets import folding, order
from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import CaptionIndex, FORMATS, complete_small_sources, pool_records
from hill_confidence_compatibility_audit import evidence_roles
from hill_confidence_fit import rows
from hill_confidence_supplier_sample import identity, prepare
from hill_model import assert_inputs, bounded_stop
from teacher import FOLDER, INPUT, PROGRESS, update_current
from training_evidence_identity import training_evidence_key

from runtime.catalog import Catalog, terms
from runtime.product_names import TITLE_FIELDS
from runtime.retrieval import ProductSearch, evidence_terms
from runtime.role_retrieval import RoleRetrieval, product_fields


def candidates(config, progress, downloads):
    for stream in (pool_records(config, progress), complete_small_sources(config, progress)):
        for file, group, product in stream:
            name = FORMATS[progress["source_profile"][file]["format"]]
            supplier = product["supplier_id"] or file
            yield {**product, "file": file, "supplier_group": supplier}, group, name
    sample = downloads["sample"]
    articles = list(normalized_rows(sample))
    if len(articles) != sample["records"]:
        raise ValueError("The downloaded supplier sample is incomplete")
    for product in articles:
        info = downloads["files"][product["file"]]
        if info["sha256"] != progress["input_fingerprints"][f"DirtyInputData/{product['file']}"]:
            raise ValueError("A downloaded supplier export changed")
        yield product, identity(product["product_id"] or ""), info["format"]


def product_title(evidence):
    for field in evidence.split(" | "):
        key, _, value = field.partition(": ")
        if key.casefold() in TITLE_FIELDS and value:
            return value
    return ""


def selection_groups(scopes, target):
    queues, strata = {}, defaultdict(deque)
    for key, reservoir in sorted(scopes.items()):
        candidates = [entry[2] for entry in sorted(reservoir, reverse=True)]
        queues[key] = deque(candidates)
        strata[key[:2]].append(key)
    queue = deque(sorted(strata))
    groups, titles = set(), set()
    selected = 0
    while queue and selected < target:
        stratum = queue.popleft()
        sources = strata[stratum]
        key = sources.popleft()
        options = queues[key]
        while options:
            row = options.popleft()
            product_id = identity(row["product_id"])
            product = training_evidence_key(row)
            title_key = key[2], row["normalized_title"]
            if product_id in groups or product in groups or title_key in titles:
                continue
            groups.update((product_id, product))
            titles.add(title_key)
            selected += 1
            yield row
            break
        if options:
            sources.append(key)
        if sources:
            queue.append(stratum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    began = monotonic()
    progress = read_json(PROGRESS)
    stop = bounded_stop(began, config, progress, reserve=35)
    catalog = Catalog(ROOT / config["current_catalog"])
    captions = CaptionIndex(catalog)
    downloads = read_json(ROOT / config["download_profile"])
    excluded_ids, excluded_evidence = set(), set()
    for panel in config["excluded_panels"]:
        for row in rows(panel):
            if row.get("product_id"):
                excluded_ids.add(identity(row["product_id"]))
            excluded_evidence.add(training_evidence_key(row))

    samples, counts, candidate_ids = defaultdict(list), Counter(), set()
    for row, original_group, format_name in candidates(config, progress, downloads):
        if monotonic() >= stop:
            raise TimeoutError("The fingerprinted supplier pool did not finish scanning")
        counts["scanned"] += 1
        if row["reason"] or not row["product_id"]:
            counts["invalid"] += 1
            continue
        if identity(row["product_id"]) in excluded_ids:
            counts["prior_product"] += 1
            continue
        title = product_title(row["evidence"])
        if not title:
            counts["without_title"] += 1
            continue
        product, host = evidence_roles(row["evidence"])
        title_key = folding(title)
        words = len(set(terms(" ".join(product))))
        if host:
            bucket = "compatibility"
        elif len(title_key.split()) <= 2 and 0 < words <= 5:
            bucket = "short description"
        elif 2 <= len(title_key.split()) <= 8 and 6 <= words <= 40 and captions.match(row["evidence"]):
            bucket = "title and detail"
        else:
            continue
        counts[bucket] += 1
        if training_evidence_key(row) in excluded_evidence:
            counts["prior_evidence"] += 1
            continue
        source = row["file"]
        key = (bucket, format_name, source)
        group = sha256(f"{source}|{original_group}|{row['product_id']}".encode()).hexdigest()
        if group in candidate_ids:
            continue
        candidate_ids.add(group)
        rank = -int.from_bytes(order(config["seed"], group), "big")
        reservoir = samples[key]
        if len(reservoir) >= config["reservoir_per_source"] and rank <= reservoir[0][0]:
            continue
        candidate = {**row, "original_group_sha256": group, "normalized_title": title_key, "sampling_role": bucket,
                     "candidate_format": format_name, "candidate_id": f"role-source-{group[:24]}"}
        entry = rank, candidate["candidate_id"], candidate
        if len(reservoir) < config["reservoir_per_source"]:
            heappush(reservoir, entry)
        else:
            heapreplace(reservoir, entry)

    lexical = ProductSearch(catalog)
    weighted = WeightedIndex(catalog, terms)
    role_index = RoleRetrieval(catalog, lexical, "role_chars")
    selected, source_hashes = [], {}
    for row in selection_groups(samples, config["target"]):
        source = row["file"]
        if source not in source_hashes:
            source_hashes[source] = digest(INPUT / source)
            if source_hashes[source] != progress["input_fingerprints"][f"DirtyInputData/{source}"]:
                raise ValueError("A supplier input changed after session preparation")
        provenance = {"format": row["candidate_format"], "sha256": source_hashes[source]}
        if monotonic() >= stop:
            raise TimeoutError("The selected supplier menu comparison did not finish")
        proposal = prepare(row, provenance, weighted, lexical, role_index, terms, evidence_terms, product_fields)
        selected.append({**proposal, "id": row["candidate_id"], "label_status": "unreviewed"})
    if len(selected) < min(config["target"], 30):
        raise ValueError("Too few independent real source proposals were available for review")
    output = FOLDER / f"{config['id']}.json"
    report = {
        "catalog": catalog.version, "panel": persist(output.with_suffix(".jsonl.gz"), selected),
        "new_model_forwards": 0, "scope_counts": counts,
        "sample_roles": Counter(row["sampling_role"] for row in selected),
        "formats": Counter(row["format"] for row in selected),
        "languages": Counter(row["language"] for row in selected),
        "sources": Counter(row["source"] for row in selected), "seconds": monotonic() - began,
    }
    write_json(output, report)
    update_current(phase="Prepared unscored real supplier groups for independent review",
                   hill_metrics={"unreviewed source groups": len(selected), "previously known labels used": 0},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
