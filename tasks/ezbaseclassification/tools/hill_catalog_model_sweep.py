"""Measure the fitted model on a resumable breadth-first exact catalog sweep."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import monotonic

from baseline import PROMPT, summarize
from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs, bounded_stop, conversation, load_components, model_scores, top_result
from hill_rank_margin import choose
from teacher import FOLDER, PROGRESS, RELEASE, TASK, update_current


def priority(seed, identity):
    return sha256(f"{seed}|{identity}".encode()).digest()


def earlier_leaves(descriptors):
    leaves = set()
    for descriptor in descriptors:
        path = ROOT / descriptor["path"]
        if digest(path) != descriptor["sha256"]:
            raise ValueError("The earlier model coverage trace changed")
        with path.open(encoding="utf-8") as stream:
            for pair in map(json.loads, stream):
                row = pair[descriptor["arm"]]
                if row["expected"]:
                    leaves.add(row["expected"])
    return leaves


def breadth_plan(config):
    measured = earlier_leaves(config["earlier_predictions"])
    reference = {row["id"]: row for row in normalized_rows(config["menus"])}
    best, controls = {}, []
    for row in normalized_rows(config["panel"]):
        if row["partition"] != "protected model evaluation":
            raise ValueError("A catalog conformance case entered the held-out sweep")
        if row["expected"] in measured:
            continue
        menu = reference[row["id"]]
        if (menu["expected"], menu["group"]) != (row["expected"], row["group"]):
            raise ValueError("A catalog shortlist belongs to another product")
        candidate = {**row, "original_evidence": row["evidence"],
                     "evidence": menu["projected_evidence"] or row["evidence"],
                     "menu": menu["menus"]["sold_projection"], "role": menu["role_transform"]}
        if not row["expected"]:
            controls.append(candidate)
            continue
        order = priority(config["seed"], row["id"])
        if row["expected"] not in best or order < best[row["expected"]][0]:
            best[row["expected"]] = (order, candidate)
    families = defaultdict(list)
    for order, candidate in best.values():
        families[candidate["group"]].append((order, candidate))
    branches = defaultdict(deque)
    for family in sorted(families, key=lambda label: priority(config["seed"], label)):
        branches[family.split("/", 1)[0]].append(deque(row for _, row in sorted(families[family])))
    pending = deque((root, queue) for root, queue in sorted(branches.items()))
    controls = deque(sorted(controls, key=lambda row: priority(config["seed"], row["id"])))
    positives = 0
    while pending:
        root, queues = pending.popleft()
        family = queues.popleft()
        yield family.popleft()
        if family:
            queues.append(family)
        if queues:
            pending.append((root, queues))
        positives += 1
        if controls and positives % config["control_spacing"] == 0:
            yield controls.popleft()
    yield from controls


def breakdown(results):
    subsets = defaultdict(list)
    for row in results:
        for field in ("role", "fixture_language", "format", "source_basis", "choice_locale"):
            subsets[f"{field}::{row[field]}"].append(row)
    return {key: summarize(rows) for key, rows in subsets.items()}


def verify_catalog_diagnostic(rows, checkpoint, fitted_paths):
    events = read_json(checkpoint / "training.json")["events"]
    positives = {event["expected"] for event in events if event.get("expected") and event.get("answer") != "X"}
    if any(not row["expected"] or row["group"] != row["expected"].rpartition("/")[0]
           or row.get("partition") != "catalog conformance"
           or (row["expected"] in positives) != fitted_paths for row in rows):
        raise ValueError("A catalog diagnostic contains a path outside its declared fitting exposure")


def cpu_checkpoint(progress, config):
    descriptor = config.get("cpu_float32_checkpoint")
    if descriptor is None:
        return progress
    path = (ROOT / descriptor).resolve()
    if not path.is_relative_to(FOLDER) or config.get("device") != "cpu":
        raise ValueError("The converted weight reference is restricted to this CPU experiment")
    artifact = read_json(path)
    model = artifact["model"]
    base = progress["model"]
    weight = "model.safetensors"
    if (not (ROOT / model["download_path"]).resolve().is_relative_to(FOLDER)
            or artifact["dtype"] != "float32" or artifact["original_weights_sha256"] != base["files"][weight]
            or model["id"] != base["id"] or model["revision"] != base["revision"]
            or {key: value for key,value in model["files"].items() if key != weight}
            != {key: value for key,value in base["files"].items() if key != weight}):
        raise ValueError("The Float32 reference requires the same approved weights and sidecars")
    os.environ.setdefault("HF_MODULES_CACHE", str(FOLDER / "transformers-modules"))
    return {**progress, "model": model}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=35)
    checkpoint = verify_checkpoint(config["adapter"])
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    typed_locale = config.get("typed_choice_locale")
    assortment = None
    if typed_locale:
        sys.path.insert(0, str(TASK / "deliverables"))
        from agenttrained.runtime.catalog_locale import CatalogChoiceLocale

        assortment = CatalogChoiceLocale(catalog)
    leaves = set(catalog.leaves)
    incoming = config.get("plan")
    if incoming:
        ordered = list(normalized_rows(incoming))
        frozen_plan = incoming
    else:
        ordered = list(breadth_plan(config))
        frozen_plan = persist(FOLDER / "frozen-current-leaf-model-sweep.jsonl.gz", ordered)
    plan_exact = sum(bool(row["expected"]) for row in ordered)
    start = config["start_at"]
    rows = ordered[start:start + config["target_records"]]
    if not rows or start < 0:
        raise ValueError("The requested sweep slice contains no eligible case")
    scope = config.get("sweep_role", "coverage")
    if scope in {"unmeasured_leaf_catalog_diagnostic", "fitted_leaf_catalog_diagnostic"}:
        verify_catalog_diagnostic(rows, checkpoint, scope == "fitted_leaf_catalog_diagnostic")
    else:
        verify_panel_exposure({row["id"]: row for row in rows}, checkpoint)
    if any(len(row["menu"]) > 8 or set(row["menu"]) - leaves or len(set(row["menu"])) != len(row["menu"])
           or row["expected"] and row["expected"] not in leaves for row in rows):
        raise ValueError("The sweep contains an invalid current-catalog menu")
    device = config.get("device", "auto")
    update_current(phase=f"Loaded a bounded slice from {plan_exact:,} exact catalog cases",
                   hill_metrics={"starting index": start, "planned models cases": len(rows)}, device=device)
    _, product_type, model = load_components(cpu_checkpoint(progress, config), adapter=checkpoint.as_posix(), device=device)
    cpu_threads = config.get("cpu_threads")
    if cpu_threads is not None:
        if model.device != "cpu" or type(cpu_threads) is not int or cpu_threads < 1:
            raise ValueError("The CPU thread count requires a positive integer on the CPU backend")
        model.torch.set_num_threads(cpu_threads)
    instruction = PROMPT.read_text()
    found, errors = [], defaultdict(list)
    decision_types = Counter()
    trace = FOLDER / f"{config['id']}.jsonl"
    last = started
    with trace.open("x", encoding="utf-8") as output:
        for row in rows:
            if monotonic() >= stop:
                break
            menu = row["menu"]
            choice_locale = row["language"]
            if choice_locale == "und" and assortment and assortment.match(row["evidence"]) == typed_locale:
                choice_locale = typed_locale
            if menu:
                prompt_row = {**row, "language": choice_locale}
                text = conversation(prompt_row, menu, instruction, product_type, catalog,
                                    unknown_choice_locales=config["unknown_choice_locales"])
                encoded = model.encode(text)
                scores, seconds = model_scores(model, [encoded], [menu])
                result = choose(top_result(row, menu, scores[0], 0, seconds), config["rank_margins"])
            else:
                result = {**{key: row[key] for key in ("id", "group", "expected", "kind", "format", "language",
                                                       "fixture_language")}, "prediction": None, "answer": "X",
                          "gap": None, "menu": [], "scores": {}, "seconds": 0}
            result.update(role=row["role"], source_basis=row["scope_evidence"], source=row["source"],
                          case_index=start + len(found), choice_locale=choice_locale)
            found.append(result)
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
            expected, issued = row["expected"], result["prediction"]
            if not expected:
                reason = "invalid ambiguity issue" if issued else "correct review"
            elif issued == expected:
                reason = "correct exact"
            elif expected not in menu:
                reason = "missing expected option"
            elif not issued:
                reason = "exact case reviewed"
            else:
                reason = "wrong category issued"
            decision_types[reason] += 1
            if reason not in {"correct exact", "correct review"} and len(errors[reason]) < 20:
                errors[reason].append({"id": row["id"], "expected": expected, "prediction": issued,
                                       "role": row["role"], "evidence": row["evidence"][:400], "menu": menu})
            if monotonic() - last >= 30:
                last = monotonic()
                update_current(phase=f"Scored {len(found):,} additional catalog cases from index {start:,}",
                               hill_metrics=dict(decision_types), device=model.device)
    if not found:
        raise TimeoutError("The planned sweep slice did not score any cases")
    result_path = FOLDER / f"{config['id']}.json"
    report = {"catalog": catalog.version, "model": config["adapter"], "plan": frozen_plan, "plan_exact": plan_exact,
              "range": [start, start + len(found)], "requested_in_slice": len(rows),
              "device": model.device, "cpu_threads": model.torch.get_num_threads() if model.device == "cpu" else None,
              "sweep_role": scope,
              "typed_choice_locale": typed_locale,
              "typed_locale_cases": sum(row["choice_locale"] != row["language"] for row in found),
              "distinct_families": len({row["group"] for row in found}), "stats": summarize(found),
              "decisions": decision_types, "breakdowns": breakdown(found), "examples": errors,
              "trace": {"path": trace.relative_to(ROOT).as_posix(), "sha256": digest(trace)}, "seconds": monotonic() - started}
    write_json(result_path, report)
    update_current(phase=f"Verified fitted decisions across {len(found):,} additional current catalog probes",
                   hill_metrics=dict(decision_types),
                   provenance={"path": result_path.relative_to(ROOT).as_posix(), "sha256": digest(result_path)}, device=model.device)


if __name__ == "__main__":
    main()
