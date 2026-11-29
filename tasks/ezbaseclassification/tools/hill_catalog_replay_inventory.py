"""Reconstruct a catalog replay corpus from frozen references and reviewed traces."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_model import assert_inputs
from teacher import FOLDER, update_current


def verified_json(descriptor):
    path = ROOT / descriptor["path"]
    if digest(path) != descriptor["sha256"]:
        raise ValueError(f"Archived reference changed: {descriptor['path']}")
    return read_json(path)


def eligible_sources(inventory, configuration_dir, official):
    chosen, controls, unmatched = {}, {}, Counter()
    indexed = {}
    for trace in inventory:
        run = configuration_dir / Path(trace["path"]).with_suffix(".json").name
        config = read_json(run)
        frozen = config.get("plan") or config["panel"]
        name = (frozen["path"], frozen["sha256"])
        if name not in indexed:
            indexed[name] = {row["id"]: row for row in normalized_rows(frozen)}
        source = indexed[name]
        observed = list(source_rows(trace))
        if len(observed) != trace["records"]:
            raise ValueError(f"Archived trace is incomplete: {trace['path']}")
        for historical in observed:
            expected = historical.get("expected")
            if expected and (expected not in official or expected in chosen):
                continue
            index = historical["id"]
            if not expected and index in controls:
                continue
            row = source.get(index)
            if row is None or any(row[key] != historical[key] for key in ("group", "expected", "format")):
                unmatched["unlinked source or changed metadata"] += 1
                continue
            evidence = row.get("original_evidence") or row.get("evidence")
            if not evidence:
                unmatched["missing original text"] += 1
                continue
            linked = {
                **{key: row[key] for key in ("id", "group", "expected", "format", "language", "fixture_language", "kind")},
                **{key: row[key] for key in ("source", "location", "product_id", "supplier_id", "reason") if key in row},
                "evidence": evidence,
                "historical_trace": trace["path"],
                "frozen_source": frozen["path"],
            }
            if expected:
                chosen[expected] = linked
            else:
                controls[index] = linked
    return chosen, controls, dict(unmatched)


def summarize_inventory(records):
    return {
        "records": len(records),
        "families": len({row["group"] for row in records}),
        "branches": len({row["group"].split("/", 1)[0] for row in records}),
        "languages": dict(Counter(row["fixture_language"] for row in records)),
        "formats": dict(Counter(row["format"] for row in records)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    started = monotonic()
    assert_inputs(config)
    proof = verified_json(config["catalog_ledger"])
    manifest = verified_json(config["coverage_manifest"])
    inventory = verified_json(manifest["configuration"])
    if proof["catalog"] != manifest["catalog"] or proof["catalog"] != config["catalog"]:
        raise ValueError("The historical proof uses a different official taxonomy")
    official = {row["path"] for row in normalized_rows(proof["per_leaf"]) if row["independent_model"]}
    if len(official) != proof["coverage"]["independent paths"]:
        raise ValueError("The independent path inventory does not reconcile")
    references, controls, unmatched = eligible_sources(inventory["model_traces"], Path("experiments/configs"), official)
    missing = sorted(official - references.keys())
    cases = sorted((*references.values(), *controls.values()), key=lambda row: (row["group"], row["id"]))
    if len({row["id"] for row in cases}) != len(cases):
        raise ValueError("The reconstructed corpus uses a case identifier for different references")
    output = FOLDER / f"{config['id']}.json"
    report = {
        "catalog": proof["catalog"], "protected_reference_paths": len(official),
        "reconstructed_reference_paths": len(references), "unlinked_paths": missing,
        "unmatched_trace_rows": unmatched, "eligible": summarize_inventory(list(references.values())),
        "controls": summarize_inventory(list(controls.values())),
        "corpus": persist(output.with_suffix(".jsonl.gz"), cases),
        "series": config["coverage_manifest"], "catalog_ledger": config["catalog_ledger"],
        "new_model_forwards": 0, "seconds": monotonic() - started,
    }
    write_json(output, report)
    update_current(phase=f"Reconstructed {len(references):,} earlier labeled level-4 paths from archived sources",
                   hill_metrics={"available reference paths": len(references), "missing paths": len(missing),
                                 "review controls": len(controls), "new model forwards": 0},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
