"""Compare a frozen sold-subject review rule on held-out decisions."""

import argparse
from pathlib import Path
from time import monotonic

from baseline import summarize
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_family_calibration import registered_cases
from hill_confidence_fit import rows
from hill_confidence_sold_subject_features import SoldSubjectEvidence
from hill_evaluate import paired_measures
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference, terms
from teacher import FOLDER, update_current


def compare(name, descriptor, cases):
    archive = read_json(ROOT / descriptor)
    source = {row["id"]: row for row in rows(archive["panel"])}
    outcomes = rows(archive["accepted"])
    if source.keys() != {row["id"] for row in outcomes}:
        raise ValueError("The sold-subject audit has unmatched input and outcome IDs")
    flags = {case["id"]: case["features"] for case in cases}
    pairs, changes = [], []
    for original in outcomes:
        item = source[original["id"]]
        features = flags.get(original["id"])
        candidate = original
        if features and (features[0] or features[1]):
            if not original["prediction"] or original["status"] != "classified":
                raise ValueError("A sold-subject review must refer an issued outcome")
            candidate = {**original, "prediction": None, "status": "needs_review", "confidence": None,
                         "reason": {"Code": "contradictory_product_context"}}
            changes.append({
                "id": item["id"], "cohort": name, "group": item["group"], "expected": original["expected"],
                "previous": original["prediction"], "previous_confidence": original["confidence"],
                "fixture_language": original["fixture_language"], "format": original["format"],
                "features": features, "evidence": item["evidence"],
            })
        pairs.append((original, candidate))
    return pairs, changes


def measure(pairs):
    return {"before": summarize(before for before, _ in pairs), "after": summarize(after for _, after in pairs),
            "paired": paired_measures(pairs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    began = monotonic()
    _, recipe, catalog, _, _, profile = load_reference("cpu")
    if profile is None or profile.identifier != config["profile_id"] or catalog.version != config["catalog"]:
        raise ValueError("The active reference differs from the frozen sold-subject comparison")
    role = SoldSubjectEvidence(catalog, terms)
    cases = registered_cases(config, profile, catalog, recipe, (ROOT / config["prompt"]).read_text(), role)
    reports, all_pairs, changed = {}, [], []
    for name, archive in config["cohorts"].items():
        scope = [case for case in cases if case["cohort"] == name]
        pairs, actions = compare(name, archive, scope)
        reports[name] = {**measure(pairs), "referred": len(actions)}
        all_pairs.extend(pairs)
        changed.extend(actions)
    if len({before["id"] for before, _ in all_pairs}) != len(all_pairs):
        raise ValueError("The sold-subject comparison reused a product decision")
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {
        "catalog": catalog.version, "profile": profile.identifier, "cohorts": reports,
        "overall": measure(all_pairs), "changed": changed,
        "trace": persist(output.with_suffix(".jsonl.gz"),
                         ({"id": before["id"], "before": before, "after": after} for before, after in all_pairs)),
        "new_model_forwards": 0, "seconds": monotonic() - began,
    })
    update_current(phase="Compared a frozen sold-role review condition on matched CPU outcomes",
                   hill_metrics={"matched inputs": len(all_pairs), "referred": len(changed)},
                   device="cpu", provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
