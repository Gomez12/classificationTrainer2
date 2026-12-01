"""Freeze fresh wide numeric panels and a multilingual continuation curriculum."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_evaluate import verify_checkpoint
from hill_lancedb_compounds import refined_menus
from hill_lancedb_retrieval import candidate_sets, recall
from hill_model import assert_inputs, bounded_stop, diversity_order
from hill_numeric_data import counters, families
from lancedb_catalog import CatalogSearch
from tasks.ezbaseclassification.deliverables.Cliscript.classify import ReferenceClassifier, load_reference
from teacher import FOLDER, PROGRESS, update_current


def distinct(cases, blocked, limit, seed):
    admitted = []
    candidates = [case for case in cases if not families([case]) & blocked]
    for row in diversity_order(candidates, 2 * limit, seed, blocked):
        keys = families([row])
        if not keys & blocked:
            admitted.append(row)
            blocked.update(keys)
        if len(admitted) == limit:
            break
    return admitted


def normalize_language_sample(source, blocked, catalog, seed, limit):
    selected = {}
    available = Counter()
    for row in normalized_rows(source):
        if (row["language"] != "de" or families([row]) & blocked
                or (row["expected"] and row["expected"] not in catalog.nodes)):
            continue
        group = row["group"]
        priority = sha256(f"{seed}|{row['id']}".encode()).digest()
        if group not in selected or priority < selected[group][0]:
            selected[group] = priority, row
        available["rows"] += 1
    candidates = [{**row, "source": "registered German source-shaped synthetic curriculum"}
                  for _, row in selected.values() if row["evidence"]]
    available["groups"] = len(candidates)
    return distinct(candidates, blocked.copy(), limit, seed), available


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    started = monotonic()
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=45)
    assert_inputs(config)
    classifier = ReferenceClassifier(*load_reference(), "cpu")
    if classifier.base_reference != progress["model"]:
        raise ValueError("The continuation uses a different reference model")
    catalog = classifier.catalog
    previous = {key: read_json(verify_checkpoint(value) / "training.json")["events"]
                for key, value in config["checkpoints"].items()}
    observed = [row for trace in config["observed"] for row in rows(trace)]
    original_training, previous_numeric = map(rows, (config["prior_curriculum"], config["previous_development"]))
    protected = set()
    for path in config["protected"]:
        evidence = read_json(ROOT / path)
        protected.update(evidence.get("family_ids", evidence.get("reserved_families", ())))
    inherited = set().union(*(families(events) for events in previous.values()))
    reserve = {key: rows(value) for key, value in config["prior_reserved"].items()}
    blocked = inherited | families(observed) | families(original_training) | families(previous_numeric)
    panels = {}
    for key, cases in reserve.items():
        wanted = [case for case in cases if len(case["menus"][config["policy"]]) == 200]
        panels[key] = distinct(wanted, blocked, config["sizes"][key], config["seed"])
    for key in ("verified_supplier_development", "golden_synthetic_exploration"):
        candidates = [case for case in previous_numeric if case["cohort"] == key
                      and len(case["menus"][config["policy"]]) == 200]
        disallowed = inherited | families(observed) | families(original_training)
        disallowed.update(set().union(*(families(panel) for panel in panels.values())))
        panels[key] = distinct(candidates, disallowed, config["sizes"][key], config["seed"])

    no_training = families(previous["fitted"]) | protected | families(previous_numeric) | families(observed)
    no_training.update(set().union(*(families(panel) for panel in reserve.values())))
    prior = distinct(original_training, no_training.copy(), config["sizes"]["reused_training"], config["seed"])
    no_training.update(families(prior))
    german, german_pool = normalize_language_sample(config["german_source"], no_training, catalog,
                                                    config["seed"], config["sizes"]["german_training"])

    def open_index(key):
        desc = config[key]
        return CatalogSearch(ROOT / desc["path"], catalog.version, desc["snapshot_sha256"])

    word, compound = open_index("word_index"), open_index("compound_index")
    extra = []
    for case in german:
        if monotonic() >= stop:
            raise TimeoutError("The reserved German curriculum did not finish candidate retrieval")
        original = {**case, "menus": candidate_sets(classifier, word, case)}
        extra.append({**original, "menus": refined_menus(compound, original)})
        if len(extra) % 12 == 0:
            update_current(phase=f"Retrieved 200-path menus for {len(extra)} additional training groups",
                           hill_metrics={"new German training groups": len(extra)}, device="cpu")
    layout = prior + extra
    panels["training"] = diversity_order(layout, len(layout), config["seed"])
    evaluation = [case for name, panel in panels.items() if name != "training" for case in panel]
    if empty := [name for name, panel in panels.items() if not panel]:
        raise ValueError(f"The numeric partitions have no eligible families: {empty}")
    if families(panels["training"]) & families(evaluation):
        raise ValueError("The final numeric training and evaluation families overlap")
    traces = {}
    for name, cases in panels.items():
        frozen = [{**case, "cohort": name} for case in cases]
        traces[name] = {"trace": persist(FOLDER / f"{config['id']}-{name}.jsonl.gz", frozen),
                        "profile": counters(frozen), "recall": recall(frozen)}
    seconds = monotonic() - started
    receipt = FOLDER / f"{config['id']}.json"
    write_json(receipt, {"catalog": catalog.version, "splits": traces, "german_pool": german_pool,
                         "new_german_groups": len(extra), "registered_training_groups": len(prior), "seconds": seconds})
    total = sum(len(cases) for cases in panels.values())
    update_current(phase=f"Froze {total} separate multilingual numeric training and evaluation cases", device="cpu",
                   hill_metrics={"frozen cases": total, "cases per minute": total * 60 / seconds,
                                 "new German groups": len(extra)},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)})


if __name__ == "__main__":
    main()
