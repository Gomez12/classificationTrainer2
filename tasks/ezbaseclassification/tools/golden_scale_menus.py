"""Freeze reusable candidate lists and bounded evaluation batches for the prepared corpus."""

import argparse
from collections import Counter, defaultdict, deque
from pathlib import Path
import sys
from time import monotonic

from breadth_datasets import order
from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from hill_panels import menu_views
from teacher import CATALOG, FOLDER, RELEASE, TASK, update_current


RETRIEVAL_POLICY = "first_four_preserved"


def family_first(rows, seed):
    families = defaultdict(deque)
    for row in sorted(rows, key=lambda case: order(seed, case["id"])):
        families[row["group"]].append(row)
    pending = deque(sorted(families, key=lambda family: order(seed, family)))
    while pending:
        family = pending.popleft()
        yield families[family].popleft()
        if families[family]:
            pending.append(family)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    source = read_json(ROOT / config["dataset"])
    started = monotonic()
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import evidence_terms

    catalog = Catalog(CATALOG)
    index = WeightedIndex(catalog, terms)
    records = list(family_first(list(normalized_rows(source["normalized"])), config["seed"]))
    if len(records) != source["records"] or len({row["id"] for row in records}) != len(records):
        raise ValueError("The prepared panel has incomplete or repeated product identities")
    target = FOLDER / "evaluation-batches"
    target.mkdir(exist_ok=False)
    stats = Counter()
    by_source = defaultdict(Counter)
    examples = []
    all_candidates = []
    batches = []
    for start in range(0, len(records), config["batch_size"]):
        batch = records[start:start + config["batch_size"]]
        candidates = []
        for row in batch:
            menus = menu_views(index, row, terms, evidence_terms)
            selected = menus[RETRIEVAL_POLICY]
            leaf = row["expected"]
            if any(option not in catalog.nodes or option.count("/") != 3 for option in selected):
                raise ValueError("A frozen menu references an invalid catalog leaf")
            for scope in (stats, by_source[row["source"]]):
                scope["records"] += 1
                scope["eligible"] += bool(leaf)
                scope["exact_offered"] += bool(leaf and leaf in selected)
                scope["full_menus"] += len(selected) == 8
                scope["empty_menus"] += not selected
                scope["review_controls"] += leaf is None
            if leaf and leaf not in selected and len(examples) < 12:
                examples.append({"id": row["id"], "source": row["source"], "expected": leaf, "menu": selected})
            info = {"id": row["id"], "menus": menus}
            candidates.append(info)
        all_candidates.extend(candidates)
        number = len(batches) + 1
        batches.append({"id": number, "offset": start, "records": len(batch),
                        "independent_families": len({row["group"] for row in batch}),
                        "exact": sum(bool(row["expected"]) for row in batch),
                        "review_controls": sum(row["expected"] is None for row in batch),
                        "panel": persist(target / f"{number:03d}-products.jsonl.gz", batch),
                        "menus": persist(target / f"{number:03d}-menus.jsonl.gz", candidates)})
        if number % 20 == 0:
            update_current(phase=f"Prepared shortlist batches for {stats['records']:,} Golden Synthetic products",
                           breadth_datasets={"records with frozen menus": stats["records"], "ready batches": number})
    menus = persist(FOLDER / "golden-scale-menus.jsonl.gz", all_candidates)
    result = {**source, "menus": menus, "batches": batches, "batch_size": config["batch_size"],
              "retrieval_policy": RETRIEVAL_POLICY, "retrieval_metrics": stats, "retrieval_by_source": by_source,
              "example_missing_offers": examples, "paired_model_results_at_preparation": 0,
              "preparation_experiment": config["id"], "menu_preparation_seconds": monotonic() - started,
              "label_evidence": "Official EZ-base caption and source-specific fixture; review controls contain two "
                                "observed sibling variants without a selected item.",
              "limitations": [
                  "The family-first panel reflects supported category anchors from the supplier exports.",
                  "Exact and review references describe constructed products and models can be compared after inference.",
                  "Exclude these families from future training draws, including the earlier large catalog curriculum."]}
    manifest = TASK / "datasets/checkdata/goldensynthetic" / f"{source['id']}.manifest.json"
    write_json(manifest, result)
    receipt = {"manifest": manifest.relative_to(TASK).as_posix(), "sha256": digest(manifest),
               "records": stats["records"], "exact_offered": stats["exact_offered"],
               "eligible": stats["eligible"], "batches": len(batches), "seconds": monotonic() - started}
    write_json(FOLDER / "golden-scale-ready.json", receipt)
    update_current(phase=f"Ready for evaluation: {stats['records']:,} products in {len(batches)} frozen batches",
                   provenance=receipt, breadth_datasets={"prepared records": stats["records"],
                                                         "matched model outcomes": 0, "ready batches": len(batches)},
                   device="cpu")


if __name__ == "__main__":
    main()
