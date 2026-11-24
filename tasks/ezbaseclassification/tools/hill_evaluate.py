"""Compare an adapted checkpoint with hash-pinned baseline predictions on identical prompts."""

import argparse
from collections import Counter, defaultdict, deque
from contextlib import contextmanager, nullcontext
from hashlib import sha256
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import monotonic

from baseline import PROMPT, summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import (OPTION_SYMBOLS, assert_inputs, bounded_stop, breakdown, conversation, diversity_order,
                        load_components, model_scores, top_result)
from hill_rank_margin import choose as ranked_decision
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


def verify_panel_exposure(source, checkpoint):
    training = read_json(checkpoint / "training.json")
    trained = {row["group"] for row in training["events"]}
    if any(row["group"] in trained or (row["expected"] and row["expected"].rpartition("/")[0] in trained)
           for row in source.values()):
        raise ValueError("The evaluation and fitted families overlap")


@contextmanager
def active_adapter(model, name):
    previous = model.active_adapter
    model.set_adapter(name)
    try:
        yield
    finally:
        model.set_adapter(previous)


def balanced_panel(rows, seed, target):
    if target <= 0:
        return []
    families = len({row["group"] for row in rows})
    by_source = defaultdict(list)
    for row in rows:
        if "source" in row:
            by_source[row["source"]].append(row)
    first = []
    represented = set()
    for _, items in sorted(by_source.items()):
        available = (row for row in items if row["group"] not in represented)
        candidate = min(available, key=lambda row: (not bool(row["expected"]),
                                                   sha256(f"{seed}|{row['id']}".encode()).digest()), default=None)
        if candidate is not None:
            first.append(candidate)
            represented.add(candidate["group"])
            if len(first) == target:
                return first
    first += diversity_order(rows, min(target, families) - len(first), seed, excluded=represented)
    if len(first) >= target:
        return first
    sampled = {row["id"] for row in first}
    variants = defaultdict(deque)
    for row in sorted(rows, key=lambda item: sha256(f"{seed}|{item['id']}".encode()).digest()):
        if row["id"] not in sampled:
            variants[row["group"]].append(row)
    pending = deque(row["group"] for row in first if variants[row["group"]])
    while pending and len(first) < target:
        family = pending.popleft()
        first.append(variants[family].popleft())
        if variants[family]:
            pending.append(family)
    return first


def evaluation_summary(rows):
    result = breakdown(rows)
    sources = defaultdict(list)
    groups = defaultdict(Counter)
    for row in rows:
        if "source" in row:
            sources[row["source"]].append(row)
        if row["expected"]:
            group = groups[row["group"]]
            group["valid"] += 1
            group["exact"] += row["expected"] == row["prediction"]
    result.update((f"source::{source}", summarize(cases)) for source, cases in sources.items())
    group_accuracy = (sum(group["exact"] / group["valid"] for group in groups.values()) / len(groups)
                      if groups else None)
    return result, {"eligible_groups": len(groups), "overall_exact": group_accuracy}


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
    verify_panel_exposure(source, checkpoint)
    archived = config.get("baseline")
    comparison = config.get("comparison_adapter")
    shared_threshold = config.get("shared_score_baseline_threshold")
    challenger_menus = config.get("challenger_menus")
    rank_policy = config.get("rank_margin_policy")
    evidence_policy = config.get("evidence_policy")
    if evidence_policy and (evidence_policy != "explicit_reference_only" or not archived or challenger_menus):
        raise ValueError("Evidence-role comparison requires a cached reference on identical menus")
    if evidence_policy:
        reference = read_json(ROOT / config["baseline_report"])
        if (reference["diagnostics"] != archived or reference["checkpoint"] != config["adapter"]
                or reference["rank_margin_policy"] != rank_policy
                or reference["unknown_choice_locales"] != config.get("unknown_choice_locales", [])
                or config.get("baseline_arm") != "fitted"):
            raise ValueError("Reusing unchanged evidence requires the same adapter, instructions and decision policy")
    unknown_choice_locales = config.get("unknown_choice_locales", ())
    width = config.get("menu_width", 8)
    if not 1 <= width <= len(OPTION_SYMBOLS):
        raise ValueError("The requested shortlist width is outside the supported option symbols")
    symbols = OPTION_SYMBOLS[:width]
    if sum((bool(archived), bool(comparison), shared_threshold is not None)) > 1:
        raise ValueError("Choose one comparison arm")
    if challenger_menus and not archived:
        raise ValueError("A changed shortlist comparison requires a frozen reference arm")
    if rank_policy and shared_threshold is None and not (archived or comparison):
        raise ValueError("A rank-margin comparison requires an explicit reference arm")
    comparison_folder = verify_checkpoint(comparison) if comparison else None
    if comparison_folder:
        verify_panel_exposure(source, comparison_folder)
    if archived:
        path = ROOT / archived["path"]
        if digest(path) != archived["sha256"]:
            raise ValueError("The frozen baseline predictions differ")
        with path.open(encoding="utf-8") as handle:
            outcomes = map(json.loads, handle)
            if name := config.get("baseline_arm"):
                outcomes = (row[name] for row in outcomes)
            if challenger_menus:
                menu_index = {row["id"]: row["menus"][config["challenger_retrieval_policy"]]
                              for row in normalized_rows(challenger_menus)}
                tasks = [(source[row["id"]], menu_index[row["id"]], row) for row in outcomes]
            else:
                tasks = [(source[row["id"]], row["menu"], row) for row in outcomes]
    else:
        menu_index = {row["id"]: row["menus"][config["retrieval_policy"]]
                      for row in normalized_rows(config["menus"])}
        if menu_index.keys() != source.keys():
            raise ValueError("The frozen menu and input panels have different identities")
        panel = balanced_panel(list(source.values()), config["seed"], config["target_records"])
        tasks = [(row, menu_index[row["id"]], None) for row in panel]
    if language := config.get("detected_language_filter"):
        tasks = [task for task in tasks if task[0]["language"] == language]
    first = config.get("start_at", 0)
    tasks = tasks[first:][:config.get("comparison_limit")]
    instruction = PROMPT.read_text()
    update_current(phase=f"Opening verified adapter and {len(tasks)} matched family cases")
    catalog, product_type, model = load_components(progress, adapter=checkpoint.as_posix())
    if challenger_menus:
        leaves = set(catalog.leaves)
        if any(len(menu) > width or len(set(menu)) != len(menu) or set(menu) - leaves for _, menu, _ in tasks):
            raise ValueError("A new shortlist contains duplicates, unknown choices or too many options")
    comparison_mode = model.model.disable_adapter
    if comparison_folder:
        model.model.load_adapter(comparison_folder.as_posix(), adapter_name="comparison", local_files_only=True)
        model.model.eval()

        def comparison_mode():
            return active_adapter(model.model, "comparison")

    changed_evidence = 0
    reused_unchanged = 0
    if evidence_policy:
        from hill_reference_roles import evidence_without_reference

    cases = []
    trace = FOLDER / f"{config['id']}.jsonl"
    started = monotonic()
    cutoff = config["threshold"]
    scope = config["panel_label"]
    last_report = started
    with trace.open("x", encoding="utf-8") as handle:
        for row, menu, baseline in tasks:
            if monotonic() >= stop:
                break
            changed = False
            if evidence_policy:
                evidence = evidence_without_reference(row["evidence"])
                changed = evidence != row["evidence"]
                if changed:
                    row = {**row, "evidence": evidence}
                    changed_evidence += 1
            encoded = None if evidence_policy and not changed else model.encode(conversation(row, menu, instruction, product_type, catalog, symbols=symbols,
                                                unknown_choice_locales=unknown_choice_locales))

            def evaluate(mode):
                if not menu:
                    return {**{key: row[key] for key in
                               ("id", "group", "expected", "format", "language", "fixture_language", "kind")},
                            "prediction": None, "answer": "X", "gap": None, "menu": [], "scores": {}, "seconds": 0}
                with mode:
                    scores, seconds = model_scores(model, [encoded], [menu], symbols=symbols)
                return top_result(row, menu, scores[0], cutoff, seconds)

            if baseline:
                if (baseline["group"], baseline["expected"], baseline["format"]) != (
                    row["group"], row["expected"], row["format"]
                ):
                    raise ValueError("A cached outcome refers to a different article")
                if evidence_policy and not changed:
                    fitted = dict(baseline)
                    reused_unchanged += 1
                else:
                    fitted = evaluate(nullcontext())
            elif shared_threshold is not None:
                fitted = evaluate(nullcontext())
                baseline = (top_result(row, menu, fitted["scores"], shared_threshold, fitted["seconds"])
                            if menu else dict(fitted))
            elif len(cases) % 2 == 0:
                baseline, fitted = evaluate(comparison_mode()), evaluate(nullcontext())
            else:
                fitted, baseline = evaluate(nullcontext()), evaluate(comparison_mode())
            if rank_policy:
                fitted = ranked_decision(fitted, rank_policy)
                if comparison:
                    baseline = ranked_decision(baseline, rank_policy)
            if "source" in row:
                baseline["source"] = fitted["source"] = row["source"]
            cases.append((baseline, fitted))
            handle.write(json.dumps({"base": baseline, "fitted": fitted}, ensure_ascii=False) + "\n")
            handle.flush()
            if monotonic() - last_report >= 20:
                last_report = monotonic()
                current = {name: summarize([pair[i] for pair in cases]) for i, name in enumerate(("base", "fitted"))}
                groups = len({pair[0]["group"] for pair in cases})
                update_current(phase=f"Compared both model versions on {len(cases)} products across {groups} groups",
                               hill_metrics=current["fitted"], scores={scope: current},
                               pairs=len(cases), paired=paired_measures(cases), device=model.device)
    total = monotonic() - started
    summaries = {arm: evaluation_summary([pair[idx] for pair in cases]) for idx, arm in enumerate(("base", "fitted"))}
    methods = {arm: measurements[0] for arm, measurements in summaries.items()}
    receipt = {"path": trace.relative_to(ROOT).as_posix(), "sha256": digest(trace)}
    report = {"methods": methods, "pairs": len(cases), "target_families": len(tasks),
              "paired": paired_measures(cases), "diagnostics": receipt, "threshold": cutoff,
              "checkpoint": config["adapter"], "device": model.device, "cached_baseline": bool(archived),
              "comparison_adapter": comparison, "shared_score_baseline_threshold": shared_threshold,
              "rank_margin_policy": rank_policy, "menu_width": width, "unknown_choice_locales": unknown_choice_locales,
              "evidence_policy": evidence_policy, "changed_evidence": changed_evidence,
              "cached_unchanged": reused_unchanged,
              "frozen_order_range": [first, first + len(cases)],
              "groups": len({row[0]["group"] for row in cases}),
              "group_weighted_exact": {arm: data[1] for arm, data in summaries.items()},
              "seconds": total, "pairs_per_minute": 60 * len(cases) / total,
              "rss_bytes": getrusage(RUSAGE_SELF).ru_maxrss}
    if not cases:
        raise RuntimeError("The measured comparison did not complete a pair")
    write_json(FOLDER / f"{config['id']}.json", report)
    update_current(phase=f"Completed the comparison for {len(cases)} products across {report['groups']} groups",
                   scores={scope: {name: measures["all"] for name, measures in methods.items()}},
                   hill_metrics=methods["fitted"]["all"], baseline_metrics=methods["base"]["all"],
                   pairs=len(cases), paired=report["paired"], diagnostics=receipt,
                   resource_usage={"seconds": total, "rss_bytes": report["rss_bytes"]}, device=model.device)


if __name__ == "__main__":
    main()
