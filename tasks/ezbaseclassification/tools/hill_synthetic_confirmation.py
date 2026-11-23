"""Freeze fresh protected synthetic families and both eight-option retrieval policies."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop, diversity_order
from hill_multiview_menus import candidate_menus, record_measure
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current


def previously_seen(config):
    visited = {row["expected"].rpartition("/")[0] for reference in config["native_panels"]
               for row in normalized_rows(reference) if row["expected"]}
    for reference in config["prior_synthetic_pairs"]:
        path = ROOT / reference["path"]
        if digest(path) != reference["sha256"]:
            raise ValueError("Prior matched synthetic trace changed")
        with path.open(encoding="utf-8") as stream:
            visited.update(json.loads(line)["base"]["group"] for line in stream)
    return visited


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=25)
    seen = previously_seen(config)
    untouched = [row for row in normalized_rows(config["panel"]) if row["group"] not in seen]
    distinct = {row["group"] for row in untouched}
    selected = diversity_order(untouched, min(config["target_families"], len(distinct)), config["seed"])
    ids = {row["id"] for row in selected}
    frozen = {row["id"]: row["menus"] for row in normalized_rows(config["menus"]) if row["id"] in ids}
    if frozen.keys() != ids or len({row["group"] for row in selected}) != len(selected):
        raise ValueError("The new holdout did not preserve matching identities and unique families")
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.retrieval import ProductSearch
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(CATALOG)
    lexical = ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    metrics = defaultdict(Counter)
    valid = set(catalog.leaves)

    def offers():
        for row in selected:
            if monotonic() >= stop:
                raise TimeoutError("Unable to freeze complete menus for the new protected subset")
            candidates = candidate_menus(row, frozen[row["id"]], lexical, roles, product_fields)
            retained = {key: candidates[key] for key in ("reference_eight", "fused_eight", "protected_two_eight")}
            for key, choice in retained.items():
                if set(choice) - valid or len(choice) != len(set(choice)):
                    raise ValueError("Invalid or duplicate protected catalog choices")
                record_measure(metrics[key], choice, retained["reference_eight"], row["expected"])
            yield {"id": row["id"], "menus": retained}

    evidence = persist(FOLDER / f"{config['id']}-evidence.jsonl.gz", selected)
    menus = persist(FOLDER / f"{config['id']}-menus.jsonl.gz", offers())
    summary = {"families": len(selected), "previous_families": len(seen), "eligible_pool_families": len(distinct),
               "exact": sum(bool(row["expected"]) for row in selected),
               "review_controls": sum(not row["expected"] for row in selected),
               "evidence": evidence, "menus": menus, "metrics": metrics,
               "languages": Counter(row["fixture_language"] for row in selected),
               "sources": Counter(row["source"] for row in selected), "seconds": monotonic() - started}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, summary)
    update_current(phase=f"Froze menus and references for {len(selected)} unused protected synthetic families",
                   breadth_datasets={"independent confirmation families": len(selected), "review controls": summary["review_controls"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
