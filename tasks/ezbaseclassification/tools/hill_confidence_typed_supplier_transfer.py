"""Find independent original articles for a fixed physical type option policy."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import monotonic

from breadth_datasets import order
from breadth_retrieval import WeightedIndex
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_diverse_supplier_captions import source_rows
from hill_confidence_fit import rows
from hill_confidence_qualified_options_panel import product_fields_with_specifications
from hill_confidence_supplier_sample import identity, prepare
from hill_corroborated_supplier_types import compile_rules, nominate, source_fields
from hill_model import assert_inputs, bounded_stop
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference, terms
from teacher import FOLDER, INPUT, PROGRESS, update_current
from training_evidence_identity import training_evidence_key

from runtime.retrieval import ProductSearch, evidence_terms
from runtime.role_retrieval import RoleRetrieval, product_fields


def scan(config, progress, profile, rules, stop):
    previous = [row for panel in config["excluded_panels"] for row in rows(panel)]
    excluded_ids = {identity(row["product_id"]) for row in previous if row.get("product_id")}
    excluded_text = {training_evidence_key(row) for row in previous}
    best = {}
    counts, scopes = Counter(), Counter()
    last_update = monotonic()
    for row, original_group, format_name in source_rows(config, progress, profile):
        if monotonic() >= stop:
            raise TimeoutError("The fixed type scan did not complete all registered inputs")
        counts["rows"] += 1
        counts["full_download_rows"] += row.get("complete_download_scan", False)
        if monotonic() - last_update > 45:
            update_current(phase=f"Checked fixed type conditions on {counts['rows']:,} input rows",
                           hill_metrics=dict(counts), device="cpu")
            last_update = monotonic()
        sku = row["product_id"]
        if row["reason"] or not sku:
            continue
        title, _, _ = source_fields(row["evidence"], product_fields)
        if not title:
            continue
        matching = [key for key, (_, fields) in rules.items() if all(regex.search(title) for regex in fields["title"])]
        if len(matching) != 1:
            continue
        kind, = matching
        nominated, path, _ = nominate(row["evidence"], rules, product_fields_with_specifications)
        if identity(sku) in excluded_ids or training_evidence_key(row) in excluded_text:
            counts["previously_registered"] += 1
            continue
        scope = "qualifies" if nominated else "related title"
        scopes[kind, scope] += 1
        counts[scope] += 1
        group = sha256(f"{row['file']}|{original_group}".encode()).hexdigest()
        key = (kind, scope, row["file"], group)
        candidate = (order(config["seed"], f"{group}|{sku}"), group, row, format_name, path or rules[kind][0])
        if key not in best or candidate[0] < best[key][0]:
            best[key] = candidate
    return best, counts, {f"{kind} / {scope}": count for (kind, scope), count in scopes.items()}


def prepare_proposals(config, progress, catalog, choices, stop):
    lexical = ProductSearch(catalog)
    weighted = WeightedIndex(catalog, terms)
    role_index = RoleRetrieval(catalog, lexical, "role_chars")
    selected, seen_ids, seen_evidence, hashes = {}, set(), set(), {}
    quotas, source_quotas = Counter(), Counter()
    for (kind, scope, file, _), (_, group, row, format_name, path) in sorted(choices.items(), key=lambda pair: pair[1][0]):
        if quotas[kind, scope] >= config["per_type_scope"] or source_quotas[kind, scope, file] >= config["per_source"]:
            continue
        sku, evidence = identity(row["product_id"]), training_evidence_key(row)
        if sku in seen_ids or evidence in seen_evidence or group in selected:
            continue
        if monotonic() >= stop:
            raise TimeoutError("The selected source candidate menus did not finish")
        if file not in hashes:
            hashes[file] = digest(INPUT / file)
        if hashes[file] != progress["input_fingerprints"][f"DirtyInputData/{file}"]:
            raise ValueError("An original supplier export changed after preparing the session")
        metadata = {"format": format_name, "sha256": hashes[file]}
        prepared = prepare(row, metadata, weighted, lexical, role_index, terms, evidence_terms, product_fields)
        selected[group] = {**prepared, "id": f"typed-source-{group[:24]}", "model_group_sha256": group,
                           "candidate_rule": kind, "candidate_hint": path, "nomination_scope": scope,
                           "label_status": "unreviewed"}
        seen_ids.add(sku)
        seen_evidence.add(evidence)
        quotas[kind, scope] += 1
        source_quotas[kind, scope, file] += 1
    return list(selected.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=35)
    catalog = load_reference("cpu")[2]
    rules = compile_rules(catalog, config["rules"])
    if any(not conditions["title"] for _, conditions in rules.values()):
        raise ValueError("Every source type requires an explicit title scope")
    choices, scan_counts, scopes = scan(config, progress, read_json(ROOT / config["download_profile"]), rules, stop)
    proposed = prepare_proposals(config, progress, catalog, choices, stop)
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"catalog": catalog.version, "scan": scan_counts, "raw_scopes": scopes,
                        "selected": Counter(f"{row['candidate_rule']} / {row['nomination_scope']}" for row in proposed),
                        "formats": Counter(row["format"] for row in proposed),
                        "languages": Counter(row["fixture_language"] for row in proposed),
                        "sources": Counter(row["source"] for row in proposed),
                        "panel": persist(output.with_suffix(".jsonl.gz"), proposed),
                        "new_model_forwards": 0, "training_eligible": False, "seconds": monotonic() - started})
    update_current(phase="Prepared unscored original supplier groups for fixed type transfer checks",
                   hill_metrics={"independent unreviewed source groups": len(proposed), **scan_counts}, device="cpu",
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
