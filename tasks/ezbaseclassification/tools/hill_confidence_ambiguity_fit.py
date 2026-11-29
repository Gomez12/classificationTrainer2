"""Fit experimental suggestion probabilities on archived ambiguous decisions."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_family_calibration import split_keys
from hill_confidence_fit import FOLDS, fit, fold_key, predict, rows, weights
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference, terms
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_context import ConfidenceContext
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_features import features
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_pasted_supplier import confidence_evidence
from teacher import FOLDER, update_current

from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
from runtime.role_retrieval import product_fields


def softmax(values):
    scores = np.asarray(values, dtype=float)
    weights = np.exp(scores - scores.max())
    return weights / weights.sum()


def gather(config, catalog, context):
    cases, all_keys = [], set()
    for name, path in config["cohorts"].items():
        document = read_json(ROOT / path)
        if document["catalog"] != catalog.version:
            raise ValueError("The replay belongs to a different catalogue")
        inputs = {row["id"]: row for row in rows(document["panel"])}
        all_keys.update(key for article in inputs.values() for key in split_keys(article))
        outcomes = rows(document["accepted"])
        if inputs.keys() != {row["id"] for row in outcomes}:
            raise ValueError("Ambiguous decisions have no complete original input panel")
        for row in outcomes:
            reason = row["reason"]
            if isinstance(reason, dict):
                reason = reason.get("Code")
            if row["status"] != "needs_review" or reason != "ambiguous_product":
                continue
            original = inputs[row["id"]]
            if any(row[key] != original[key] for key in ("expected", "group", "format", "menu")):
                raise ValueError("The recorded shortlist differs from its source")
            menu, scores = row["menu"], row["scores"]
            letters = [chr(ord("A") + index) for index in range(len(menu))] + ["X"]
            if not menu or row["answer"] == "X" or set(scores) != set(letters) or not row["reference_key"]:
                raise ValueError("A recorded ambiguous answer is missing matching class scores")
            expected = row["expected"]
            index = menu.index(expected) if expected in menu else len(menu)
            evidence = confidence_evidence(original["evidence"], terms)
            cases.append({
                "id": row["id"], "group": row["group"], "cohort": name.rsplit("-", 1)[0],
                "source": original.get("supplier_group") or name, "keys": sorted(split_keys(original)),
                "menu": menu, "expected": expected, "actual_index": index, "correct": index < len(menu),
                "raw": softmax([scores[letter] for letter in letters]).tolist(),
                "features": features(evidence, menu, scores, "A", catalog, terms, product_fields, context),
            })
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("A decision was used more than once")
    return cases, all_keys


def rank_probabilities(size, decay):
    return softmax(-decay * np.arange(size))


def fit_suggestion(cases, settings):
    presence = fit(cases, **settings)
    exact = [case for case in cases if case["correct"]]
    if not exact:
        raise ValueError("At least one exact candidate is needed to fit rank probabilities")
    group_weights = weights(exact)

    def loss(decay):
        values = [-np.log(rank_probabilities(len(case["menu"]), decay)[case["actual_index"]]) for case in exact]
        return float(group_weights @ values)

    decay = min((index / 4 for index in range(13)), key=loss)
    return {"presence": presence, "decay": decay}


def suggest(model, cases):
    presence = predict(model["presence"], cases)
    return [np.append(probability * rank_probabilities(len(case["menu"]), model["decay"]), 1 - probability)
            for case, probability in zip(cases, presence)]


def measure(cases, probabilities):
    if not cases:
        return {"cases": 0}
    w = weights(cases)
    losses, log_losses, top_five_errors, mean_top_five = [], [], [], []
    eligible = offered = found = 0
    for case, values in zip(cases, probabilities):
        actual = case["actual_index"]
        labels = np.zeros(len(values))
        labels[actual] = 1
        losses.append(float(np.sum((values - labels) ** 2)))
        log_losses.append(float(-np.log(max(1e-9, values[actual]))))
        ranked = np.argsort(-values[:-1], kind="stable")[:5]
        retrieved = actual in ranked
        top_five = float(values[ranked].sum())
        mean_top_five.append(top_five)
        top_five_errors.append((top_five - retrieved) ** 2)
        eligible += case["expected"] is not None
        offered += case["correct"]
        found += retrieved
    return {"cases": len(cases), "groups": len({case["group"] for case in cases}),
            "eligible": eligible, "eligible_offered": offered, "exact_in_top_five": found,
            "multiclass_brier": float(w @ losses), "log_loss": float(w @ log_losses),
            "top_five_brier": float(w @ top_five_errors), "mean_top_five_probability": float(w @ mean_top_five)}


def by_cohort(cases, probabilities):
    scopes = defaultdict(list)
    for case, probability in zip(cases, probabilities):
        scopes[case["cohort"]].append((case, probability))
    return {"overall": measure(cases, probabilities),
            **{name: measure(*zip(*values)) for name, values in sorted(scopes.items())}}


def held_out_predictions(cases, settings, mode):
    partitions = defaultdict(list)
    for case in cases:
        key = sha256(f"ambiguous-suggestions|{fold_key(case, mode)}".encode()).digest()
        partitions[int.from_bytes(key[:4], "big") % FOLDS].append(case)
    examples, probabilities = [], []
    for number, held in sorted(partitions.items()):
        blocked = {key for case in held for key in case["keys"]}
        training = [case for key, group in partitions.items() if key != number for case in group
                    if not blocked.intersection(case["keys"])]
        fitted = fit_suggestion(training, settings)
        examples.extend(held)
        probabilities.extend(suggest(fitted, held))
    return by_cohort(examples, probabilities)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    began = monotonic()
    _, _, catalog, _, _, _ = load_reference("cpu")
    context = ConfidenceContext(catalog, terms, TITLE_FIELDS, DESCRIPTION_FIELDS, include_inline=True)
    cases, source_keys = gather(config, catalog, context)
    output = FOLDER / f"{config['id']}.json"
    if not cases:
        raise ValueError("No ambiguous-product cases reached calibration measurement")
    report = {"catalog": catalog.version, "cases": len(cases),
              "raw_choice_softmax": by_cohort(cases, [np.array(case["raw"]) for case in cases]),
              "new_model_forwards": 0}
    if config["operation"] == "fit":
        protected = {key for panel in config["reserved_panels"] for row in rows(panel) for key in split_keys(row)}
        if protected & source_keys:
            raise ValueError("A reserved product or family appears in suggestion calibration")
        report["candidates"] = {}
        for name, settings in config["candidates"].items():
            report["candidates"][name] = {
                "fitted": fit_suggestion(cases, settings),
                "folds": {mode: held_out_predictions(cases, settings, mode) for mode in ("group", "source")},
            }
        report["fit_source_keys"] = sorted(source_keys)
    elif config["operation"] == "confirm":
        frozen = read_json(ROOT / config["fitted"])
        if frozen["catalog"] != catalog.version or source_keys & {tuple(key) for key in frozen["fit_source_keys"]}:
            raise ValueError("Suggestion confirmation must use disjoint groups in the same catalogue")
        model = frozen["candidates"][config["candidate"]]["fitted"]
        predictions = suggest(model, cases)
        report["candidate"] = config["candidate"]
        report["suggestions"] = by_cohort(cases, predictions)
        report["trace"] = persist(output.with_suffix(".jsonl.gz"), [
            {"id": case["id"], "group": case["group"], "cohort": case["cohort"],
             "catalogue_target": case["expected"], "exact_in_menu": case["correct"],
             "no_supported_option_probability": float(probabilities[-1]),
             "other_offered_options_probability": float(probabilities[5:-1].sum()),
             "suggestions": [{"path": path, "confidence": float(value)}
                             for path, value in zip(case["menu"][:5], probabilities[:5])]}
            for case, probabilities in zip(cases, predictions)
        ])
    else:
        raise ValueError("Unknown suggestion calibration operation")
    write_json(output, {**report, "seconds": monotonic() - began})
    update_current(phase="Measured separate probabilities on archived ambiguous answers",
                   hill_metrics={"ambiguous decisions": len(cases)}, device="cpu",
                   provenance={"path": output.relative_to(ROOT).as_posix(),"sha256": digest(output)})


if __name__ == "__main__":
    main()
