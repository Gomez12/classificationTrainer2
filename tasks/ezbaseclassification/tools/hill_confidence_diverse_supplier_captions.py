"""Sample additional source articles for independent catalog adjudication."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
from pathlib import Path
from time import monotonic

from breadth_datasets import folding, order
from breadth_retrieval import WeightedIndex
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import CaptionIndex
from hill_confidence_compatibility_audit import evidence_roles
from hill_confidence_fit import rows
from hill_confidence_sold_subject_features import related_parts
from hill_confidence_supplier_role_candidates import candidates, product_title
from hill_confidence_supplier_sample import identity, prepare
from hill_model import assert_inputs, bounded_stop
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.preview_input import iter_file_products
from teacher import FOLDER, INPUT, PROGRESS, update_current
from training_evidence_identity import training_evidence_key

from runtime.catalog import Catalog, terms
from runtime.retrieval import ProductSearch, evidence_terms
from runtime.role_retrieval import RoleRetrieval, product_fields


def referenced_caption(captions, evidence):
    matches = {}
    for _, _, reference in related_parts(evidence):
        if hit := captions.match("Name: " + reference):
            matches.setdefault(hit[0], set()).update(hit[1])
    return next(iter(matches.items())) if len(matches) == 1 else None


def source_rows(config, progress, profile):
    if not config.get("downloaded_only"):
        yield from candidates(config, progress, profile)
    for file in config.get("full_downloads", ()):
        metadata = profile["files"][file]
        path = INPUT / file
        expected = progress["input_fingerprints"][f"DirtyInputData/{file}"]
        if metadata["sha256"] != expected or digest(path) != expected:
            raise ValueError("A full supplier export differs from the verified download inventory")
        for product in iter_file_products(path, path.suffix.lower()):
            yield {**vars(product), "file": file, "supplier_group": product.supplier_id or file,
                   "complete_download_scan": True}, identity(product.product_id or ""), metadata["format"]


def proposals(config, progress, profile, captions, excluded_ids, excluded_families, stop, allowed_families=None):
    by_source, counts = {}, Counter()
    reference_only = config.get("matched_role") == "referenced subject"
    minimum_product_words = 2 if reference_only else 5
    denied_references = set(config.get("excluded_reference_families", ()))
    for row, original_group, format_name in source_rows(config, progress, profile):
        counts["scanned"] += 1
        counts["scanned_full_download"] += row.get("complete_download_scan", False)
        if monotonic() >= stop:
            raise TimeoutError("The full supplier scope did not finish scanning")
        if row["reason"] or not row["product_id"] or identity(row["product_id"]) in excluded_ids:
            counts["ineligible_id"] += 1
            continue
        title = product_title(row["evidence"])
        if not title or len(folding(title).split()) > 20:
            continue
        match = referenced_caption(captions, row["evidence"]) if reference_only else captions.match(f"Name: {title}")
        if not match:
            continue
        leaf, locales = match
        family = leaf.rpartition("/")[0]
        if allowed_families is not None and family not in allowed_families:
            counts["outside confirmation scope"] += 1
            continue
        if (reference_only and family in denied_references) or (not reference_only and family in excluded_families):
            counts["prior_family"] += 1
            continue
        product, _ = evidence_roles(row["evidence"])
        if len(set(terms(" ".join(product)))) < minimum_product_words:
            counts["sparse_product"] += 1
            continue
        locale = row["language"]
        if locale == "und" and len(locales) == 1:
            locale = next(iter(locales))
        source = row["file"]
        picked = sha256(f"{source}|{original_group}|{row['product_id']}".encode()).hexdigest()
        key = (format_name, locale, source, family)
        rank = order(config["seed"], picked)
        previous = by_source.get(key)
        if previous is None or rank < previous[0]:
            by_source[key] = (rank, picked, leaf, row)
        counts["qualified"] += 1
        counts["full_download_qualified"] += row.get("complete_download_scan", False)
    return by_source, counts


def balanced(rows_by_source, max_cases, excluded_evidence, source_limit=None):
    by_format = defaultdict(deque)
    by_supplier = defaultdict(list)
    for (format_name, language, supplier, family), (rank, group, leaf, row) in rows_by_source.items():
        by_supplier[(format_name, language, supplier)].append((rank, group, family, leaf, row))
    for lookup, examples in sorted(by_supplier.items()):
        by_format[lookup[:2]].append((lookup, deque(sorted(examples, key=lambda entry: entry[:2]))))
    strata = deque(sorted(by_format))
    families, ids, evidence = set(), set(), set(excluded_evidence)
    sources = Counter()
    while strata and len(families) < max_cases:
        stratum = strata.popleft()
        suppliers = by_format[stratum]
        lookup, options = suppliers.popleft()
        source = lookup[2]
        while options and (source_limit is None or sources[source] < source_limit):
            _, identifier, family, leaf, row = options.popleft()
            product_id, key = identity(row["product_id"]), training_evidence_key(row)
            if family in families or product_id in ids or key in evidence:
                continue
            families.add(family)
            ids.add(product_id)
            evidence.add(key)
            sources[source] += 1
            yield lookup, identifier, leaf, row
            break
        if options and (source_limit is None or sources[source] < source_limit):
            suppliers.append((lookup, options))
        if suppliers:
            strata.append(stratum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    began = monotonic()
    progress = read_json(PROGRESS)
    stop = bounded_stop(began, config, progress, reserve=25)
    catalog = Catalog(ROOT / config["current_catalog"])
    captions = CaptionIndex(catalog)
    profile = read_json(ROOT / config["download_profile"])
    prior = [row for panel in config["excluded_panels"] for row in rows(panel)]
    blocked_ids = {identity(row["product_id"]) for row in prior if row.get("product_id")}
    reserved = set(read_json(ROOT / config["protection_registry"])["family_ids"])
    confirmation_only = config.get("reserved_confirmation") is True
    allowed_families = reserved if confirmation_only else None
    blocked_families = set() if confirmation_only else reserved
    blocked_families.update(row["expected"].rpartition("/")[0] for row in prior if row.get("expected"))
    blocked_families.update(
        family for row in prior for field in ("group", "contrast_group")
        if (family := row.get(field)) and family.count("/") == 2 and family in catalog.nodes
    )
    blocked_evidence = {training_evidence_key(row) for row in prior}
    pool, counts = proposals(config, progress, profile, captions, blocked_ids, blocked_families, stop, allowed_families)
    lexical = ProductSearch(catalog)
    weighted = WeightedIndex(catalog, terms)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    selected, hashes = [], {}
    matched_role = config.get("matched_role", "distinct title caption")
    for (format_name, _, file), group, leaf, row in balanced(
            pool, config["target"], blocked_evidence, config.get("source_limit")):
        if monotonic() >= stop:
            raise TimeoutError("The selected supplier candidate lists were not completed")
        if file not in hashes:
            hashes[file] = digest(INPUT / file)
        if hashes[file] != progress["input_fingerprints"][f"DirtyInputData/{file}"]:
            raise ValueError("A balanced supplier export changed during the Teacher session")
        metadata = {"format": format_name, "sha256": hashes[file]}
        sample = prepare(row, metadata, weighted, lexical, roles, terms, evidence_terms, product_fields)
        selected.append({**sample, "id": f"caption-source-{group[:24]}", "original_group_sha256": group,
                         "candidate_hint": leaf, "sampling_role": matched_role,
                         "label_status": "unreviewed"})
    if not selected and not config.get("full_downloads"):
        raise ValueError("No independent supplier caption candidates qualified")
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {
        "catalog": catalog.version, "panel": persist(output.with_suffix(".jsonl.gz"), selected),
        "scan": counts, "unreviewed_catalog_families": len(selected), "matched_role": matched_role,
        "reserved_confirmation_only": confirmation_only, "training_eligible": False,
        "formats": Counter(item["format"] for item in selected),
        "languages": Counter(item["fixture_language"] for item in selected),
        "sources": Counter(item["source"] for item in selected),
        "new_model_forwards": 0, "seconds": monotonic() - began,
    })
    update_current(phase="Sampled distinct supplier caption families for independent review",
                   hill_metrics={"supplier groups to adjudicate": len(selected)}, device="cpu",
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
