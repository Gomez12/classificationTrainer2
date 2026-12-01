"""Freeze numerically supervised training examples and independent 200-path test cases."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_evaluate import verify_checkpoint
from hill_lancedb_compounds import refined_menus
from hill_lancedb_retrieval import candidate_sets, recall
from hill_model import assert_inputs, bounded_stop, diversity_order
from lancedb_catalog import CatalogSearch
from tasks.ezbaseclassification.deliverables.Cliscript.classify import ReferenceClassifier, load_reference
from teacher import FOLDER, PROGRESS, update_current


def families(cases):
    result = {case["group"] for case in cases}
    result.update(case["expected"].rpartition("/")[0] for case in cases if case.get("expected"))
    return result


def counters(cases):
    return {"cases": len(cases), "groups": len({case["group"] for case in cases}),
            "families": len({case["expected"].rpartition("/")[0] for case in cases if case.get("expected")}),
            "eligible": sum(bool(case.get("expected")) for case in cases),
            "languages": Counter(case["language"] for case in cases), "formats": Counter(case["format"] for case in cases)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    started = monotonic()
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=45)
    classifier = ReferenceClassifier(*load_reference(), "cpu")
    if classifier.base_reference != progress["model"]:
        raise ValueError("The numeric examples must use the authorized reference")

    def open_index(key):
        desc = config[key]
        return CatalogSearch(ROOT / desc["path"], classifier.catalog.version, desc["snapshot_sha256"])

    word, compound = open_index("word_index"), open_index("compound_index")
    known_leaves = set(classifier.catalog.leaves)
    development = rows(config["development"])
    prior = read_json(verify_checkpoint(config["initialize_adapter"]) / "training.json")
    blocked_confirmation = families(development) | families(prior["events"])
    synthetic = rows(config["synthetic_confirmation"])
    native = rows(config["native_confirmation"])
    frozen = {}
    for label, source in (("verified_supplier_confirmation", native), ("golden_synthetic_confirmation", synthetic)):
        limit = config["confirmation_limits"][label]
        clean = [case for case in source if not families([case]) & blocked_confirmation]
        selected = diversity_order(clean, limit, config["seed"], blocked_confirmation)
        frozen[label] = selected
        blocked_confirmation.update(families(selected))

    excluded = families(development) | families(synthetic) | families(native)
    for manifest in config["protected"]:
        content = read_json(ROOT / manifest)
        excluded.update(content.get("family_ids", content.get("reserved_families", ())))
    source = rows(config["training_source"])
    eligible = [case for case in source if not families([case]) & excluded
                and (case["expected"] is None or case["expected"] in known_leaves)]
    training = diversity_order(eligible, config["training_limit"], config["seed"])
    if not training or any(not cases for cases in frozen.values()):
        raise ValueError("The independent training and confirmation sources are incomplete")
    if families(training) & (families(development) | set().union(*(families(cases) for cases in frozen.values()))):
        raise ValueError("Training and evaluation families overlap")

    outputs = {}
    count = 0
    for name, cases in {"training": training, **frozen}.items():
        measured = []
        for case in cases:
            if monotonic() >= stop:
                break
            measured_case = {**case, "cohort": name, "menus": candidate_sets(classifier, word, case)}
            menus = refined_menus(compound, measured_case)
            if any(set(menu) - known_leaves or len(set(menu)) != len(menu) for menu in menus.values()):
                raise ValueError("The frozen numeric candidate set contains invalid paths")
            measured.append({**measured_case, "menus": menus})
            count += 1
            if count % 40 == 0:
                update_current(phase=f"Prepared {count} separated numeric examples", device="cpu",
                               hill_metrics={"prepared cases": count})
        if len(measured) != len(cases):
            raise TimeoutError(f"The frozen {name} panel is incomplete")
        outputs[name] = {"trace": persist(FOLDER / f"{config['id']}-{name}.jsonl.gz", measured),
                         "profile": counters(measured), "recall": recall(measured)}
    receipt = FOLDER / f"{config['id']}.json"
    elapsed = monotonic() - started
    write_json(receipt, {"training_pool": len(eligible), "catalog": classifier.catalog.version, "splits": outputs,
                         "excluded_families": len(excluded), "seconds": elapsed})
    update_current(phase=f"Froze {count} separated training and confirmation examples", device="cpu",
                   hill_metrics={"prepared cases": count, "cases per minute": 60 * count / elapsed},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)})


if __name__ == "__main__":
    main()
