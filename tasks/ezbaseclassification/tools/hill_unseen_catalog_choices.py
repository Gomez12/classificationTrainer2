"""Measure fitted model decisions on fresh catalog leaves from unexposed families."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys
from time import monotonic

from baseline import LETTERS, PROMPT, summarize
from breadth_retrieval import normalized_rows, query_weights, WeightedIndex
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import paired_measures, verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs, bounded_stop, conversation, diversity_order, load_components, model_scores, top_result
from hill_native_retrieval import merge_menu
from hill_qualified_leaf_recall import reduced_evidence
from hill_rank_margin import choose
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current


def build_panel(config, progress, catalog, checkpoint):
    from runtime.catalog import terms
    from runtime.retrieval import evidence_terms

    training = read_json(checkpoint / "training.json")
    trained = {row["group"] for row in training["events"]}
    protected = set(read_json(ROOT / config["guard"])["family_ids"])
    changes = progress["catalog_refresh"]["comparison"]
    removed = set(changes.get("removed_paths", ())) | set(changes.get("changed_descriptions", ()))
    leaves = set(catalog.leaves) - removed
    suite = []
    for row in normalized_rows(config["panel"]):
        if row["group"] in protected and row["group"] not in trained and row["expected"] in leaves:
            text = reduced_evidence(row["evidence"])
            if text:
                suite.append({**row, "evidence": text, "source_type": "reduced catalog caption"})
    controls = [{**row, "source_type": "reference ambiguity control"} for row in normalized_rows(config["controls"])
                if not row["expected"] and row["group"] not in trained]
    choices = diversity_order(controls, config["controls_target"], config["seed"])
    cases = diversity_order(suite, config["target_records"], config["seed"], (row["group"] for row in choices))
    if len(cases) != config["target_records"] or len(choices) != config["controls_target"]:
        raise ValueError("Too few qualified independent families for the declared panel")
    # Spread controls throughout the run so a bounded partial trace can still diagnose abstention.
    stride = max(1, len(cases) // len(choices))
    rows = []
    for index, row in enumerate(cases):
        rows.append(row)
        if index % stride == 0 and choices:
            rows.append(choices.pop())
    rows.extend(choices)
    verify_panel_exposure({row["id"]: row for row in rows}, checkpoint)
    exact = WeightedIndex(catalog, terms)
    result = []
    for row in rows:
        evidence = row["evidence"]
        _, general = exact.retrieve(evidence_terms(evidence), row["language"])
        focused = exact.weighted(query_weights(evidence, terms), row["language"])
        menu = merge_menu(general[:4], focused, general)
        menu = [leaf for leaf in menu if leaf in leaves]
        result.append({**row, "menus": {"caption_panel_eight": menu}})
    return result


def status_metrics(baseline, fitted):
    result = {"no_model_first_choice": summarize(baseline), "fitted": summarize(fitted),
              "paired": paired_measures(zip(baseline, fitted)), "cohorts": {}}
    for key in ("fixture_language", "source_type", "format"):
        groups = defaultdict(list)
        for row in fitted:
            groups[row[key]].append(row)
        result["cohorts"][key] = {value: summarize(rows) for value, rows in groups.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=35)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    folder = verify_checkpoint(config["adapter"])
    catalog = Catalog(CATALOG)
    rows = build_panel(config, progress, catalog, folder)
    panel = persist(FOLDER / f"{config['id']}-panel.jsonl.gz", rows)
    update_current(phase=f"Frozen {len(rows):,} probes across new catalog families. Loading the fitted model.",
                   hill_metrics={"frozen independent families": len(rows)}, device="mps")
    catalog, product_type, model = load_components(progress, adapter=folder.as_posix())
    instruction = PROMPT.read_text()
    baseline, fitted, errors = [], [], defaultdict(list)
    last_update = started
    trace_path = FOLDER / f"{config['id']}.jsonl"
    with trace_path.open("x", encoding="utf-8") as trace:
        from json import dumps

        for row in rows:
            if monotonic() >= stop:
                break
            menu = row["menus"]["caption_panel_eight"]
            metadata = {key: row[key] for key in ("id", "group", "expected", "kind", "fixture_language", "format",
                                                 "language", "source_type")}
            old = {**metadata, "prediction": menu[0] if menu else None, "answer": "A" if menu else "X",
                   "gap": None, "menu": menu, "seconds": 0.0}
            if menu:
                tokens = model.encode(conversation(row, menu, instruction, product_type, catalog, symbols=LETTERS,
                                                   unknown_choice_locales=config["unknown_choice_locales"]))
                scores, elapsed = model_scores(model, [tokens], [menu])
                new = choose(top_result(row, menu, scores[0], 0.0, elapsed), config["rank_margin_policy"])
                new.update(metadata)
            else:
                new = {**old, "scores": {}}
            baseline.append(old)
            fitted.append(new)
            trace.write(dumps({"first_choice": old, "fitted": new}, ensure_ascii=False) + "\n")
            trace.flush()
            if row["expected"] != new["prediction"]:
                reason = ("control issued a class" if not row["expected"] else "expected missing" if row["expected"] not in menu
                          else "withheld supported class" if not new["prediction"] else "selected different class")
                if len(errors[reason]) < 20:
                    errors[reason].append({"id": row["id"], "reference": row["expected"], "prediction": new["prediction"],
                                           "evidence": row["evidence"][:550], "menu": menu, "margin": new["gap"]})
            if monotonic() - last_update >= 30:
                stats = summarize(fitted)
                last_update = monotonic()
                update_current(phase=f"Fitted model scored {len(fitted):,} of {len(rows):,} independently frozen cases",
                               hill_metrics={"scored independent families": len(fitted), "correct": stats["correct"],
                                             "eligible": stats["eligible"], "wrong": stats["wrong"],
                                             "target present": stats["eligible_candidate"]}, device="mps")
    if not fitted:
        raise RuntimeError("No fitted model decisions were recorded within the time budget")
    output = FOLDER / f"{config['id']}.json"
    report = {"panel": panel, "planned": len(rows), "paired": len(fitted), "catalog": catalog.version,
              "checkpoint": config["adapter"], "result": status_metrics(baseline, fitted), "examples": errors,
              "trace": {"path": trace_path.relative_to(ROOT).as_posix(), "sha256": digest(trace_path)},
              "seconds": monotonic() - started, "device": model.device}
    write_json(output, report)
    update_current(phase=f"Measured fitted decisions across {len(fitted):,} independent categories and controls",
                   hill_metrics=report["result"]["fitted"],
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device=model.device)


if __name__ == "__main__":
    main()
