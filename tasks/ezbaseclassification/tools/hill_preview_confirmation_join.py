"""Join complete, non-overlapping frozen confirmation cohorts for the same preview."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import monotonic

from baseline import summarize
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_model import assert_inputs
from teacher import FOLDER, update_current


def read_scores(config, descriptor):
    path = ROOT / descriptor["path"]
    if digest(path) != descriptor["sha256"]:
        raise ValueError("A confirmation score receipt changed")
    receipt = read_json(path)
    if receipt["catalog"] != config["catalog"] or receipt["confidence_profile"] != config["confidence_profile"]:
        raise ValueError("The confirmation does not use the selected preview and catalog")
    accepted = rows(receipt["accepted"])
    if summarize(accepted) != receipt["decision_metrics"]:
        raise ValueError("The archived measurements do not reconcile")
    return receipt, accepted


def check_cases(frozen, measured):
    expected = {row["id"]: row for row in frozen}
    if (len(expected) != len(frozen) or set(expected) != {row["id"] for row in measured}
            or len(expected) != len(measured)):
        raise ValueError("Each case in the frozen cohort must have exactly one outcome")
    keys = ("group", "expected", "kind", "menu", "format", "fixture_language")
    for row in measured:
        if any(row[key] != expected[row["id"]][key] for key in keys):
            raise ValueError(f"Frozen case evidence differs for {row['id']}")


def by_field(measured, extract):
    groups = defaultdict(list)
    for row in measured:
        groups[extract(row)].append(row)
    return {key: summarize(group) for key, group in sorted(groups.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    started = monotonic()
    assert_inputs(config)
    original, earlier = read_scores(config, config["original"])
    earlier_panel = rows(original["panel"])
    extension = [row for descriptor in config["extensions"] for row in read_scores(config, descriptor)[1]]
    extension_panel = rows(config["extension_panel"])
    check_cases(earlier_panel, earlier)
    check_cases(extension_panel, extension)
    panel = earlier_panel + extension_panel
    measured = earlier + extension
    if len({row["group"] for row in panel}) != len(panel) or len({row["id"] for row in panel}) != len(panel):
        raise ValueError("Confirmation cohorts share a case or product family")
    leaves = [row["expected"] for row in measured if row["expected"]]
    if len(set(leaves)) != len(leaves):
        raise ValueError("Confirmation cohorts contain repeated exact reference paths")
    target = FOLDER / f"{config['id']}.json"
    report = {
        "catalog": config["catalog"],
        "confidence_profile": config["confidence_profile"],
        "panel": persist(target.with_name(target.stem + "-panel.jsonl.gz"), panel),
        "accepted": persist(target.with_suffix(".jsonl.gz"), measured),
        "decision_metrics": summarize(measured),
        "original_metrics": summarize(earlier),
        "extension_metrics": summarize(extension),
        "by_branch": by_field(measured, lambda row: row["group"].split("/", 1)[0]),
        "by_language": by_field(measured, lambda row: row["fixture_language"]),
        "by_format": by_field(measured, lambda row: row["format"]),
        "original": config["original"], "extensions": config["extensions"],
        "new_model_forwards": 0, "seconds": monotonic() - started,
    }
    write_json(target, report)
    update_current(phase=f"Joined {len(measured)} protected independent families",
                   hill_metrics={**report["decision_metrics"], "level-1 branches": len(report["by_branch"]),
                                 "formats": len(report["by_format"]), "languages": len(report["by_language"])},
                   provenance={"path": target.relative_to(ROOT).as_posix(), "sha256": digest(target)}, device="cpu")


if __name__ == "__main__":
    main()
