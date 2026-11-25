"""Measure a second search only on reviewed products, preserving all issued outcomes."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import monotonic

from baseline import summarize
from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import paired_measures
from hill_model import assert_inputs
from hill_native_retrieval import merge_menu
from hill_rank_margin import load_arm
from teacher import FOLDER, update_current


def matched_reference(source, traces):
    panel = {row["id"]: row for row in normalized_rows(source)}
    baseline = [row for descriptor in traces for row in load_arm(descriptor)]
    ids = {row["id"] for row in baseline}
    if len(baseline) != len(ids) or not ids <= panel.keys():
        raise ValueError("A reference trace contains a missing or repeated input identity")
    for row in baseline:
        current = panel[row["id"]]
        if (row["expected"], row["group"]) != (current["expected"], current["group"]):
            raise ValueError("The frozen reference belongs to a different product")
    return baseline


def write_trace(stem, pairs):
    path = FOLDER / f"{stem}.jsonl"
    with path.open("x", encoding="utf-8") as output:
        for row in pairs:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path), "records": len(pairs)}


def prepare(config):
    baseline = matched_reference(config["panel"], config["baseline_traces"])
    options = {row["id"]: row["menus"] for row in normalized_rows(config["proposals"])}
    reviewed = [row for row in baseline if row["prediction"] is None]
    selected, candidates = [], []
    for row in reviewed:
        original = row["menu"]
        entry = options[row["id"]]
        if original != entry["fused_eight"]:
            raise ValueError("Retry proposals use a different first-pass shortlist")
        additions = [leaf for leaf in entry[config["proposal_policy"]] if leaf not in original][:2]
        if additions:
            proposal = merge_menu(original[:2], additions, original)
            selected.append(row)
            candidates.append({"id": row["id"], "additions": additions,
                               "menus": {"family_retry_eight": proposal}})
    stem = config["id"]
    return {"records": len(baseline), "reviewed": len(reviewed), "triggered": len(selected),
            "full_baseline": {**write_trace(f"{stem}-full-reference", [{"reference": row} for row in baseline]),
                              "arm": "reference"},
            "selected_baseline": {**write_trace(f"{stem}-selected-reference", [{"reference": row} for row in selected]),
                                  "arm": "reference"},
            "menus": persist(FOLDER / f"{stem}-menus.jsonl.gz", candidates),
            "review_eligible_with_missing_exact": sum(bool(r["expected"] and r["expected"] not in r["menu"]) for r in reviewed),
            "new_exact_available": sum(row["expected"] in proposal["additions"]
                                       for row, proposal in zip(selected, candidates, strict=True))}


def resolve(config):
    baseline = matched_reference(config["panel"], [config["full_baseline"]])
    menus = {row["id"]: row for row in normalized_rows(config["menus"])}
    trials = {row["id"]: row for row in load_arm(config["retry_trace"])}
    if trials.keys() != menus.keys():
        raise ValueError("The retry trace must cover every registered abstention")
    if not menus.keys() <= {row["id"] for row in baseline if row["prediction"] is None}:
        raise ValueError("The fallback included a previously issued or unrelated result")
    results, explicit = [], []
    counts = Counter()
    for old in baseline:
        new = old
        identity = old["id"]
        if identity in menus:
            attempt = trials[identity]
            proposal = menus[identity]
            if (attempt["group"], attempt["expected"], attempt["menu"]) != (
                old["group"], old["expected"], proposal["menus"]["family_retry_eight"]
            ):
                raise ValueError("The retry score is unrelated to the admitted product or menu")
            issued = attempt["prediction"]
            if issued in proposal["additions"] and attempt["gap"] >= config["minimum_gap"]:
                new = attempt
                counts["new_issue"] += 1
                counts["new_exact"] += bool(new["expected"] and issued == new["expected"])
                counts["new_wrong"] += bool(not new["expected"] or issued != new["expected"])
                if len(explicit) < 20:
                    explicit.append({"id": identity, "prediction": issued, "expected": new["expected"],
                                     "gap": attempt["gap"], "format": old["format"]})
        results.append({"base": old, "fitted": new})
    unchanged = sum(row["base"]["prediction"] == row["fitted"]["prediction"] for row in results)
    return {"records": len(results), "triggered": len(trials), "unchanged": unchanged, "accepted": counts,
            "scores": {arm: summarize(row[arm] for row in results) for arm in ("base", "fitted")},
            "paired": paired_measures((row["base"], row["fitted"]) for row in results), "examples": explicit,
            "trace": write_trace(f"{config['id']}-decisions", results)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    functions = {"prepare": prepare, "resolve": resolve}
    result = functions[config["operation"]](config)
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {**result, "seconds": monotonic() - started})
    scores = {config["panel_label"]: result["scores"]} if "scores" in result else {}
    update_current(phase=f"Verified candidate fallback {config['operation']} for {result['records']:,} products",
                   scores=scores, hill_metrics={"matched products": result["records"], "retried": result["triggered"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
