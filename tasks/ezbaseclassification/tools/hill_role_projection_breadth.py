"""Freeze additional matched F16 supplied-item panels by independent family."""

import argparse
from pathlib import Path
from random import Random

from development_scale import persist
from framework.methodology.state import read_json, write_json
from hill_catalog_replay_inventory import verified_json
from hill_confidence_fit import rows
from hill_confidence_measure import load_reference
from hill_teacher_archive_replay import breadth_order
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import AssortmentFields
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.supplied_fields import sold_item_projection

from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS


def panels_for(config):
    archive = verified_json(config["archive"])["final"]["archive_replay"]
    prior = [cohort["panel"] for item in config["exclude_experiments"]
             for cohort in verified_json(item)["cohorts"].values()]
    excluded = {row["group"] for panel in prior for row in rows(panel)}
    catalog = load_reference("cpu")[2]
    if catalog.version != archive["catalog"]:
        raise ValueError("The projection archive belongs to a different catalog")
    assortment = AssortmentFields(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    receipts, scores, corpus = [], {}, None
    for descriptor in archive["decision_receipts"]:
        receipt = verified_json(descriptor)
        if receipt["backend"] != "f16-metal":
            continue
        receipts.append(descriptor)
        if corpus is None:
            corpus = receipt["source_archive"]
        if corpus != receipt["source_archive"]:
            raise ValueError("Model receipts point to different original articles")
        batch = rows(receipt["accepted"])
        if scores.keys() & {row["id"] for row in batch}:
            raise ValueError("An F16 receipt repeats previously measured articles")
        scores.update((row["id"], row) for row in batch)
    if corpus is None or len(scores) != archive["backend_breakdown"]["f16-metal"]["pairs"]:
        raise ValueError("The complete set of F16 decisions is required")
    active, ordinary, controls = [], [], []
    for row in rows(corpus):
        if row["id"] not in scores or row["group"] in excluded:
            continue
        if not row["expected"]:
            controls.append(row)
            continue
        cleaned, _, role, _ = sold_item_projection(row["evidence"], assortment.names, assortment.descriptions)
        eligible = role == "explicit supplied and excluded roles" and cleaned != row["evidence"]
        (active if eligible else ordinary).append(row)

    seed = config["seed"]
    groups = set(excluded)

    def distinct(cases, cap=None):
        selected = []
        for case in breadth_order(cases, Random(seed)):
            if case["group"] in groups:
                continue
            selected.append(case)
            groups.add(case["group"])
            if len(selected) == cap:
                break
        return selected

    first = distinct(active)
    first_ids = {row["id"] for row in first}
    panels = {
        "additional_protected_explicit_roles": first,
        "ordinary_positive_sentinel": distinct(ordinary, config["ordinary_limit"]),
        "protected_review_sentinel": distinct(controls, config["review_limit"]),
    }
    variants = [row for row in breadth_order(active, Random(seed)) if row["id"] not in first_ids]
    return catalog.version, panels, variants, scores, receipts, prior, len(excluded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = read_json(args.config)
    catalog, panels, variants, scores, receipts, excluded, groups = panels_for(config)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    def freeze(name, panel):
        path = output.with_name(f"{output.stem}-{name}")
        return {"panel": persist(path.with_suffix(".jsonl.gz"), panel),
                "reference_scores": [persist(path.with_name(path.name + "-f16.jsonl.gz"),
                                             (scores[row["id"]] for row in panel))]}

    cohorts = {name: freeze(name, cases) for name, cases in panels.items()}
    write_json(output, {"catalog": catalog, "seed": config["seed"], "cohorts": cohorts,
                        "variant_cohort": freeze("additional_variants", variants),
                        "excluded_groups": groups, "excluded_panels": excluded, "baseline_receipts": receipts})


if __name__ == "__main__":
    main()
