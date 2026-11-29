"""Fit or assess a regularized family-evidence adjustment to the current confidence score."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np

from baseline import prompt
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_archive import reference_key
from hill_confidence_confirm import gap_interval
from hill_confidence_family_features import FEATURES, FamilyEvidence
from hill_confidence_fit import aliases, expit, metrics, rows
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference, terms
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_context import ConfidenceContext
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_features import features
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_pasted_supplier import confidence_evidence
from teacher import FOLDER, PROGRESS, update_current

from runtime.ingest import Product
from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
from runtime.role_retrieval import product_fields


def split_keys(row):
    yield from aliases(row)
    if group := row.get("contrast_group"):
        yield "group", group
        yield "family", group
    if group := row.get("group"):
        yield "family", group


def registered_cases(config, profile, catalog, recipe, instructions, evidence_context=None):
    if evidence_context is None:
        evidence_context = FamilyEvidence(catalog, terms)
    context = ConfidenceContext(catalog, terms, TITLE_FIELDS, DESCRIPTION_FIELDS, include_inline=True)
    model = read_json(PROGRESS)["model"]
    result = []
    for cohort, receipt in config["cohorts"].items():
        archive = read_json(ROOT / receipt)
        if archive["catalog"] != catalog.version:
            raise ValueError("A score receipt belongs to another catalog")
        source_rows = {row["id"]: row for row in rows(archive["panel"])}
        for outcome in rows(archive["accepted"]):
            source = source_rows[outcome["id"]]
            if any(source[key] != outcome[key] for key in ("expected", "group", "language", "format")):
                raise ValueError("The archived score belongs to a different source product")
            leaf = outcome["prediction"]
            if not leaf:
                continue
            original = source["evidence"]
            view = confidence_evidence(original, terms) if profile.pasted_supplier_fields else original
            menu, scores, winner = outcome["menu"], outcome["scores"], outcome["answer"]
            product = Product(source.get("source", "<frozen article>"), source.get("location", source["id"]),
                              source.get("product_id", source["id"]), source.get("supplier_id"),
                              original, outcome["choice_locale"], source.get("reason"))
            messages = prompt(product, catalog, menu, instructions,
                              unknown_choice_locales=recipe["catalog_option_aliases_for_unknown_language"])
            key = reference_key(model["revision"], recipe["checkpoint"]["files"], messages, menu, recipe["rank_margins"])
            if key != outcome["reference_key"]:
                raise ValueError("A previously measured forward does not match its frozen source and prompt")
            observed = features(view, menu, scores, winner, catalog, terms, product_fields, context)
            probability = profile.probability(observed)
            if archive.get("confidence_profile") == profile.identifier and outcome["confidence"] != probability:
                raise ValueError("Reproduced probability differs from the captured runtime output")
            expected = source["expected"]
            result.append({
                "id": source["id"], "group": source["group"], "cohort": cohort,
                "family": expected.rpartition("/")[0] if expected else None, "keys": sorted(split_keys(source)),
                "source": source.get("supplier_group") or cohort, "language": source["fixture_language"],
                "format": source["format"], "mode": source.get("scope_evidence") or source.get("sampling_role"),
                "expected": expected, "prediction": leaf, "correct": leaf == expected,
                "baseline": probability, "features": evidence_context.measure(original, view, leaf),
            })
    return result


def arrays(cases):
    p = np.array([case["baseline"] for case in cases], dtype=float)
    y = np.array([case["correct"] for case in cases], dtype=float)
    x = np.array([case["features"] for case in cases], dtype=float)
    clipped = np.clip(p, 0.00001, 0.99999)
    offset = np.log(clipped / (1.0 - clipped))
    return p, y, x, offset


def fit(cases, penalty, targeted_share):
    _, y, x, offset = arrays(cases)
    duplicates = Counter(case["group"] for case in cases)
    weights = np.array([1.0 / duplicates[case["group"]] for case in cases])
    targeted = np.array([case["cohort"] == "family-context" for case in cases])
    if targeted_share and np.any(targeted) and np.any(~targeted):
        weights[targeted] *= targeted_share / weights[targeted].sum()
        weights[~targeted] *= (1.0 - targeted_share) / weights[~targeted].sum()
    weights /= weights.sum()
    regularizer = np.eye(x.shape[1]) * penalty
    coefficients = np.zeros(x.shape[1])
    for _ in range(35):
        p = expit(offset + x @ coefficients)
        gradient = x.T @ ((p - y) * weights) + regularizer @ coefficients
        if np.max(np.abs(gradient)) < 1e-8:
            break
        hessian = (x.T * (p * (1.0 - p) * weights)) @ x + regularizer
        step = np.linalg.solve(hessian, gradient)
        coefficients -= step / max(1.0, np.max(np.abs(step)))
    return {"feature_order": FEATURES, "coefficients": coefficients.tolist(),
            "penalty": penalty, "targeted_share": targeted_share}


def predict(cases, specification):
    if tuple(specification["feature_order"]) != FEATURES:
        raise ValueError("The frozen feature order differs from the active implementation")
    baseline, _, x, offset = arrays(cases)
    shift = x @ specification["coefficients"]
    return np.where(shift == 0.0, baseline, np.round(expit(offset + shift), 4))


def report(cases, predictions):
    baseline = [case["baseline"] for case in cases]
    predictions = [float(value) for value in predictions]
    by_cohort = defaultdict(list)
    for index, case in enumerate(cases):
        by_cohort[case["cohort"]].append(index)
    result = {}
    for name, indexes in (("all", list(range(len(cases)))), *sorted(by_cohort.items())):
        panel = [cases[index] for index in indexes]
        old, new = [baseline[index] for index in indexes], [predictions[index] for index in indexes]
        result[name] = {
            "baseline": metrics(panel, old), "adjusted": metrics(panel, new),
            "paired_brier_difference": gap_interval(panel, new, old),
            "activated": sum(any(case["features"]) for case in panel),
            "changed": sum(left != right for left, right in zip(old, new)),
            "wrong_above_0_8": [sum(score >= 0.8 and not case["correct"] for score, case in zip(arm, panel))
                               for arm in (old, new)],
        }
    return result


def cross_validate(cases, penalty, targeted_share):
    folds = defaultdict(list)
    for case in cases:
        key = sha256(f"family-confidence-v1|{case['group']}".encode()).digest()[0]
        folds[key % 5].append(case)
    held_cases, predictions = [], []
    for number, fold in sorted(folds.items()):
        blocked = {tuple(key) for case in fold for key in case["keys"]}
        training = [case for other, values in folds.items() if number != other for case in values
                    if not blocked.intersection(map(tuple, case["keys"]))]
        fitted = fit(training, penalty, targeted_share)
        held_cases.extend(fold)
        predictions.extend(predict(fold, fitted))
    return report(held_cases, predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    began = monotonic()
    _, recipe, catalog, _, _, profile = load_reference("cpu")
    if catalog.version != config["catalog"] or not profile or profile.identifier != config["profile_id"]:
        raise ValueError("The current confidence reference does not match the experiment")
    cases = registered_cases(config, profile, catalog, recipe, (ROOT / config["prompt"]).read_text())
    if not cases:
        raise ValueError("No issued decisions reached family confidence measurement")
    output = FOLDER / f"{config['id']}.json"
    common = {"catalog": catalog.version, "baseline_profile": profile.identifier,
              "cases": len(cases), "new_model_forwards": 0}
    if config["operation"] == "fit":
        excluded = {key for panel in config["exclude_panels"] for row in rows(panel) for key in split_keys(row)}
        protected = read_json(ROOT / config["protection_registry"])["family_ids"]
        excluded.update(("family", value) for value in protected)
        rejected = [case for case in cases if excluded.intersection(map(tuple, case["keys"]))]
        if rejected:
            raise ValueError(f"{len(rejected)} training outcomes intersect an earlier or newly reserved family")
        comparison, profiles = {}, {}
        for name, arguments in config["candidates"].items():
            comparison[name] = cross_validate(cases, **arguments)
            profiles[name] = fit(cases, **arguments)
        payload = {"development_cross_validation": comparison, "profiles": profiles,
                   "training_features": persist(output.with_suffix(".jsonl.gz"), cases)}
    else:
        frozen = read_json(ROOT / config["fitted"])
        training = {tuple(key) for row in rows(frozen["training_features"]) for key in row["keys"]}
        if any(training.intersection(map(tuple, case["keys"])) for case in cases):
            raise ValueError("An evaluation family overlaps the frozen calibration fit")
        cases_and_predictions, results = [], {}
        for candidate in config["selected"]:
            adjusted = predict(cases, frozen["profiles"][candidate])
            results[candidate] = report(cases, adjusted)
            cases_and_predictions.extend({**case, "article_id": case["id"], "id": f"{case['id']}::{candidate}",
                                          "candidate": candidate, "adjusted": float(score)}
                                         for case, score in zip(cases, adjusted))
        payload = {"fitted": config["fitted"], "comparisons": results,
                   "predictions": persist(output.with_suffix(".jsonl.gz"), cases_and_predictions)}
    write_json(output, {**common, **payload, "seconds": monotonic() - began})
    update_current(phase="Measured a family-evidence adjustment on frozen CPU outcomes",
                   hill_metrics={"matched issued outcomes": len(cases), "new model forwards": 0},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
