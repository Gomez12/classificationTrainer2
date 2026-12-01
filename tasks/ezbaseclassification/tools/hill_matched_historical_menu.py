"""Isolate the effect of archived choice sets and order on fixed F16 decisions."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_archive_supplied_item_trial import score_key
from hill_catalog_replay_inventory import verified_json
from hill_confidence_fit import rows
from hill_evaluate import paired_measures
from hill_model import assert_inputs, bounded_stop
from hill_native_shortlist_retry import score_prompt
from hill_reviewed_supplier_measure import load_classifier
from hill_teacher_archive_replay import archive_index, metrics
from teacher import FOLDER, PROGRESS, update_current


def compare_case(classifier, case, original, old):
    if any(case[key] != original[key] for key in ("expected", "group", "format", "language")):
        raise ValueError(f"Original F16 row differs from the frozen article: {case['id']}")
    if original["reference_key"] != score_key(classifier, case, original["menu"]):
        raise ValueError(f"Original F16 prompt fingerprint changed: {case['id']}")
    menu = old["menu"]
    if not menu or len(menu) > 8 or len(set(menu)) != len(menu) or set(menu) - classifier.catalog.nodes.keys():
        raise ValueError(f"Invalid historical choice list: {case['id']}")
    if menu == original["menu"]:
        return "identical menu", original
    category = "order only" if set(menu) == set(original["menu"]) else "different options"
    scored = score_prompt(classifier, case, original, menu, 0)
    margins = classifier.recipe["rank_margins"]
    required = margins["first" if scored["answer"] == "A" else "later"]
    if scored["gap"] < required:
        scored["prediction"] = None
    return category, scored


def summarize_groups(groups):
    comparison = {}
    for label, measured in groups.items():
        scores = {arm: metrics([row[arm] for row in measured])
                  for arm in ("runtime_menu", "historical_menu_f16", "historical_teacher")}
        paired = paired_measures((row["runtime_menu"], row["historical_menu_f16"]) for row in measured)
        comparison[label] = {"cases": len(measured), "scores": scores, "paired": paired}
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    begun = monotonic()
    progress = read_json(PROGRESS)
    stop = bounded_stop(begun, config, progress, reserve=30)
    replay = verified_json(config["baseline_receipt"])
    baseline = rows(replay["accepted"])
    identities = {row["id"] for row in baseline}
    cases = {case["id"]: case for case in rows(replay["source_archive"]) if case["id"] in identities}
    if replay["backend"] != "f16-metal" or len(identities) != len(baseline) or cases.keys() != identities:
        raise ValueError("The bridge needs complete F16 decisions on uniquely identified archived articles")
    historical = archive_index(cases.values(), verified_json(config["coverage_configuration"])["model_traces"])
    classifier, device = load_classifier(config, progress)
    groups = defaultdict(list)
    with ExitStack() as resources:
        classifier.warm()
        resources.callback(classifier.model.close)
        for original in baseline:
            if monotonic() >= stop:
                break
            identity = original["id"]
            old = historical[identity]
            category, measured = compare_case(classifier, cases[identity], original, old)
            pair = {"id": identity, "menu_effect": category, "runtime_menu": original,
                    "historical_menu_f16": measured, "historical_teacher": old}
            groups["all"].append(pair)
            groups[category].append(pair)
            if len(groups["all"]) % 60 == 0:
                update_current(phase=f"Compared historical choice lists on {len(groups['all'])} of {len(baseline)} cases",
                               device=device, hill_metrics={"paired cases": len(groups["all"])})
    if not groups["all"]:
        raise TimeoutError("No historical choice-list comparisons finished")
    output = FOLDER / f"{config['id']}.json"
    seconds = monotonic() - begun
    report = {"catalog": classifier.catalog.version, "backend": device, "paired": len(groups["all"]),
              "target": len(baseline), "new_model_forwards": len(groups["all"]) - len(groups["identical menu"]),
              "groups": summarize_groups(groups), "seconds": seconds,
              "pairs_per_minute": len(groups["all"]) * 60 / seconds,
              "accepted": persist(output.with_suffix(".jsonl.gz"), groups["all"])}
    write_json(output, report)
    update_current(phase=f"Measured the effect of archived choices on {report['paired']} fixed F16 pairs", device=device,
                   scores={"Matched historical candidate lists": report["groups"]["all"]["scores"]},
                   hill_metrics={"paired cases": report["paired"], "pairs per minute": report["pairs_per_minute"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
