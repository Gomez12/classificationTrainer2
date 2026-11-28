"""Freeze matched catalog-caption comparisons and reconstruct compatible reference keys."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

from baseline import PROMPT
from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_model import assert_inputs, conversation
from hill_named_hierarchy_choice_labels import named_labels
from hill_selective_family_retry import write_trace
from teacher import FOLDER, PROGRESS, RELEASE, TASK, update_current


SETTINGS = ("current_catalog", "adapter", "rank_margins", "cpu_threads", "unknown_choice_locales")


def verify_original_run(descriptor, config):
    old = read_json(ROOT / descriptor["configuration"])
    for key in SETTINGS:
        if old[key] != config[key]:
            raise ValueError(f"Original model scores used a different {key}")
    if old["device"] != "cpu" or old["command"][2] != "tools/hill_catalog_model_sweep.py":
        raise ValueError("The archived scores were not produced by the validated direct evaluator")
    if old["inputs"][PROMPT.relative_to(ROOT).as_posix()] != digest(PROMPT):
        raise ValueError("The selection prompt changed after the archived evaluation")
    for name in ("tools/hill_model.py", "tools/baseline.py", "tools/hill_rank_margin.py"):
        if old["implementations"][name] != digest(TASK / name):
            raise ValueError(f"The archived chooser differs: {name}")
    return old["plan"]


def choose_cases(config, catalog, product_type, instruction, revision):
    saved, groups, seen, pairs = [], set(), set(), []
    counts = Counter()
    checked_plans = {}
    choice = {"checkpoint": config["adapter"]["files"], "revision": revision, "policy": config["rank_margins"]}
    for existing in config["development_scores"]:
        plan = verify_original_run(existing, config)
        if plan["path"] not in checked_plans:
            checked_plans[plan["path"]] = {row["id"]: row for row in normalized_rows(plan)}
        cases = checked_plans[plan["path"]]
        for raw in source_rows(existing["trace"]):
            case = cases[raw["id"]]
            locale = case["language"]
            if raw["id"] in seen or locale != raw["choice_locale"] or any(
                    case[key] != raw[key] for key in ("language", "format", "menu", "expected", "group")):
                raise ValueError("The recorded model evidence disagrees with its frozen product")
            seen.add(raw["id"])
            groups.add(raw["group"])
            if raw["prediction"] == raw["expected"]:
                continue
            counts["previous misses"] += 1
            messages = conversation(case, case["menu"], instruction, product_type, catalog,
                                    unknown_choice_locales=config["unknown_choice_locales"])
            if named_labels(messages, raw["menu"], catalog, locale) == messages:
                continue
            key = sha256(json.dumps({**choice, "messages": messages, "menu": raw["menu"]},
                                    sort_keys=True).encode()).hexdigest()
            pairs.append({"reference": {**raw, "reference_key": key}})
            saved.append(case)
    return saved, pairs, groups, counts


def frozen_pair(prefix, rows, scores):
    panel = persist(FOLDER / f"{prefix}.jsonl.gz", rows)
    trace = {**write_trace(prefix, scores), "arm": "reference"}
    return {"panel": panel, "reference_trace": trace, "families": len({row["group"] for row in rows})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.ingest import Product

    catalog = Catalog(ROOT / config["current_catalog"])
    development, paired, groups, counts = choose_cases(config, catalog, Product, PROMPT.read_text(),
                                                      progress["model"]["revision"])
    confirmation_score = {row["id"]: row for row in source_rows(config["confirmation_reference"])}
    confirmation = [row for row in normalized_rows(config["confirmation_panel"])
                    if row["group"] not in groups and row.get("contrast_group") not in groups]
    if not development or not confirmation:
        raise ValueError("Both independent comparison cohorts need source evidence")
    path = FOLDER / f"{config['id']}.json"
    report = {"catalog": catalog.version, "fitting_eligible": False, "diagnostic_counts": counts,
              "development": frozen_pair(f"{config['id']}-development", development, paired),
              "confirmation": frozen_pair(f"{config['id']}-confirmation", confirmation,
                                          [{"reference": confirmation_score[row["id"]]} for row in confirmation]),
              "seconds": monotonic() - started}
    write_json(path, report)
    update_current(phase=f"Froze {len(development)} caption diagnostics and {len(confirmation)} separated confirmation cases",
                   hill_metrics={"caption diagnostics": len(development), "confirmation families": len(confirmation)},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
