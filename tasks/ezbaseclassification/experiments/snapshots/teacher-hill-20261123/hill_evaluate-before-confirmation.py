"""Compare an adapted checkpoint with hash-pinned baseline predictions on identical prompts."""

import argparse
from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import monotonic

from baseline import PROMPT
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import (assert_inputs, bounded_stop, breakdown, conversation, load_components,
                        model_scores, top_result)
from teacher import FOLDER, PROGRESS, update_current


def paired_measures(rows):
    eligible = Counter()
    controls = Counter()
    for baseline, fitted in rows:
        target = baseline["expected"]
        old = baseline["prediction"]
        new = fitted["prediction"]
        if target:
            eligible["correct_gains"] += old != target and new == target
            eligible["correct_regressions"] += old == target and new != target
            eligible["extra_wrong_issues"] += (new is not None and new != target) and (old is None or old == target)
            eligible["fewer_wrong_issues"] += (old is not None and old != target) and (new is None or new == target)
        else:
            controls["new_correct_reviews"] += bool(old and not new)
            controls["lost_correct_reviews"] += bool(not old and new)
    return {"eligible": dict(eligible), "review_controls": dict(controls)}


def verify_checkpoint(checkpoint):
    folder = (ROOT / checkpoint["path"]).resolve()
    if not folder.is_relative_to(ROOT / ".artifacts/ezbaseclassification"):
        raise ValueError("The adapter is outside the local task artifact store")
    for name, checksum in checkpoint["files"].items():
        if (folder / name).parent != folder or digest(folder / name) != checksum:
            raise ValueError("A fitted checkpoint file did not verify")
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    entry = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(entry, config, progress, reserve=25)
    source = {row["id"]: row for row in normalized_rows(config["panel"])}
    checkpoint = verify_checkpoint(config["adapter"])
    training = read_json(checkpoint / "training.json")
    trained = {row["group"] for row in training["events"]}
    if trained.intersection(row["group"] for row in source.values()):
        raise ValueError("The evaluation and fitted families overlap")
    archived = config.get("baseline")
    if archived:
        path = ROOT / archived["path"]
        if digest(path) != archived["sha256"]:
            raise ValueError("The frozen baseline predictions differ")
        with path.open(encoding="utf-8") as handle:
            tasks = [(source[row["id"]], row["menu"], row) for row in map(json.loads, handle)]
    else:
        from hill_model import diversity_order
        menu_index = {row["id"]: row["menus"][config["retrieval_policy"]]
                      for row in normalized_rows(config["menus"])}
        panel = diversity_order((row for row in source.values() if menu_index.get(row["id"])),
                                config["target_families"], config["seed"])
        tasks = [(row, menu_index[row["id"]], None) for row in panel]
    instruction = PROMPT.read_text()
    update_current(phase=f"Opening verified adapter and {len(tasks)} matched family cases")
    catalog, product_type, model = load_components(progress, adapter=checkpoint.as_posix())
    cases = []
    trace = FOLDER / f"{config['id']}.jsonl"
    started = monotonic()
    cutoff = config["threshold"]
    last_report = started
    with trace.open("x", encoding="utf-8") as handle:
        for row, menu, baseline in tasks:
            if monotonic() >= stop:
                break
            encoded = model.encode(conversation(row, menu, instruction, product_type, catalog))

            def evaluate(mode):
                with mode:
                    scores, seconds = model_scores(model, [encoded], [menu])
                return top_result(row, menu, scores[0], cutoff, seconds)

            if baseline:
                if (baseline["group"], baseline["expected"], baseline["format"]) != (
                    row["group"], row["expected"], row["format"]
                ):
                    raise ValueError("A cached outcome refers to a different article")
                fitted = evaluate(nullcontext())
            elif len(cases) % 2 == 0:
                baseline, fitted = evaluate(model.model.disable_adapter()), evaluate(nullcontext())
            else:
                fitted, baseline = evaluate(nullcontext()), evaluate(model.model.disable_adapter())
            cases.append((baseline, fitted))
            handle.write(json.dumps({"base": baseline, "fitted": fitted}, ensure_ascii=False) + "\n")
            handle.flush()
            if monotonic() - last_report >= 20:
                last_report = monotonic()
                update_current(phase=f"Compared both model versions on {len(cases)} independent product families",
                               hill_metrics=breakdown([item[1] for item in cases])["all"],
                               pairs=len(cases), paired=paired_measures(cases), device=model.device)
    total = monotonic() - started
    methods = {arm: breakdown([pair[idx] for pair in cases]) for idx, arm in enumerate(("base", "fitted"))}
    receipt = {"path": trace.relative_to(ROOT).as_posix(), "sha256": digest(trace)}
    report = {"methods": methods, "pairs": len(cases), "target_families": len(tasks),
              "paired": paired_measures(cases), "diagnostics": receipt, "threshold": cutoff,
              "checkpoint": config["adapter"], "device": model.device, "cached_baseline": bool(archived),
              "seconds": total, "pairs_per_minute": 60 * len(cases) / total,
              "rss_bytes": getrusage(RUSAGE_SELF).ru_maxrss}
    if not cases:
        raise RuntimeError("The measured comparison did not complete a pair")
    write_json(FOLDER / f"{config['id']}.json", report)
    scope = config["panel_label"]
    update_current(phase=f"Completed the measured comparison for {len(cases)} independent families",
                   scores={scope: {name: measures["all"] for name, measures in methods.items()}},
                   hill_metrics=methods["fitted"]["all"], baseline_metrics=methods["base"]["all"],
                   pairs=len(cases), paired=report["paired"], diagnostics=receipt,
                   resource_usage={"seconds": total, "rss_bytes": report["rss_bytes"]}, device=model.device)


if __name__ == "__main__":
    main()
