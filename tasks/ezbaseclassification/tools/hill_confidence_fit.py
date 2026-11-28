"""Compare and freeze regularized correctness probabilities on grouped development data."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic
from unicodedata import normalize

import numpy as np

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_context import ConfidenceContext
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_features import FEATURES, features
from teacher import FOLDER, RELEASE, update_current


METHODS = {
    "base_rate": (),
    "choice_log_odds": (0,),
    "model_scores": (0, 1, 2, 3, 4),
    "choice_and_evidence": (0, 1, 4, 5, 6, 7, 8, 9),
    "choice_and_title": (0, 1, 4, 5, 6),
    "title_only": (5, 6, 7, 8, 9),
}
CONTEXT_METHODS = {
    "choice_and_context": (0, 1, 4, 7, 8, 10, 11, 12, 13, 14, 15),
    "choice_role_and_context": (0, 1, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15),
    "simple_choice_and_context": (0, 1, 4, 10, 11, 12, 13, 14, 15),
}
INLINE_METHODS = {
    "choice_context_and_inline": (0, 1, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19),
    "choice_inline_and_support": (0, 1, 4, 5, 7, 8, 10, 13, 14, 15, 16, 17, 18, 19),
}
FOLDS = 5


def rows(descriptor):
    path = ROOT / descriptor["path"]
    if digest(path) != descriptor["sha256"]:
        raise ValueError(f"Frozen confidence input changed: {path}")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        result = list(map(json.loads, stream))
    if len(result) != descriptor["records"] or len({row["id"] for row in result}) != len(result):
        raise ValueError(f"Expected uniquely identified confidence rows: {path}")
    return result


def aliases(row):
    yield "group", row["group"]
    if row["expected"]:
        yield "family", row["expected"].rpartition("/")[0]
    if row.get("source_group_sha256"):
        yield "source group", row["source_group_sha256"]
    if row.get("product_id"):
        yield "product", normalize("NFC", row["product_id"].casefold().strip())


def evidence_rows(cohort, archive, catalog, terms, product_fields, excluded, context=None):
    complete = {row["id"]: row for row in rows(archive["panel"])}
    for recorded in rows(archive["accepted"]):
        source = complete[recorded["id"]]
        if excluded.intersection(aliases(source)):
            continue
        predicted, expected = recorded["prediction"], recorded["expected"]
        if not predicted:
            continue
        yield {
            "id": recorded["id"], "cohort": cohort, "group": recorded["group"],
            "family": expected.rpartition("/")[0] if expected else None,
            "source": source.get("supplier_group") or cohort,
            "file": source.get("source") or source.get("file"),
            "format": recorded["format"], "language": recorded["language"],
            "expected": expected, "prediction": predicted, "correct": predicted == expected,
            "features": features(source["evidence"], recorded["menu"], recorded["scores"],
                                 recorded["answer"], catalog, terms, product_fields, context),
        }


def expit(value):
    return 1.0 / (1.0 + np.exp(-np.clip(value, -40.0, 40.0)))


def weights(cases, *, native_share=None):
    counts = Counter(row["group"] for row in cases)
    result = np.array([1.0 / counts[row["group"]] for row in cases])
    is_native = np.array([row["cohort"].startswith("native") for row in cases])
    if native_share is not None and np.any(is_native) and np.any(~is_native):
        result[is_native] *= native_share / result[is_native].sum()
        result[~is_native] *= (1.0 - native_share) / result[~is_native].sum()
    return result / result.sum()


def fit(cases, method, penalty, native_share=None, *, scale_floor=0.0, standardized_limit=None):
    selected = (METHODS | CONTEXT_METHODS | INLINE_METHODS)[method]
    sample_weights = weights(cases, native_share=native_share)
    y = np.array([row["correct"] for row in cases], dtype=float)
    x = np.array([row["features"] for row in cases])[:, selected]
    mean = np.average(x, axis=0, weights=sample_weights)
    deviation = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=sample_weights))
    deviation[deviation < 1e-8] = 1.0
    deviation = np.maximum(deviation, scale_floor)
    normalized = (x - mean) / deviation
    if standardized_limit is not None:
        normalized = np.clip(normalized, -standardized_limit, standardized_limit)
    x = np.column_stack((np.ones(len(x)), normalized))
    rate = np.clip(sample_weights @ y, 0.001, 0.999)
    beta = np.zeros(x.shape[1])
    beta[0] = np.log(rate / (1.0 - rate))
    regularizer = np.diag([1e-6] + [penalty] * len(selected))
    for _ in range(35):
        p = expit(x @ beta)
        gradient = x.T @ ((p - y) * sample_weights) + regularizer @ beta
        if np.max(np.abs(gradient)) < 1e-8:
            break
        hessian = (x.T * (p * (1.0 - p) * sample_weights)) @ x + regularizer
        step = np.linalg.solve(hessian, gradient)
        beta -= step / max(1.0, np.max(np.abs(step)))
    return {
        "feature_order": [FEATURES[index] for index in selected],
        "intercept": float(beta[0]), "means": mean.tolist(), "scales": deviation.tolist(),
        "coefficients": beta[1:].tolist(), "penalty": penalty, "native_share": native_share,
        "fit_cases": len(cases), "fit_groups": len({row["group"] for row in cases}),
        "scale_floor": scale_floor, "standardized_limit": standardized_limit,
    }


def predict(profile, cases):
    indexes = tuple(FEATURES.index(name) for name in profile["feature_order"])
    x = np.array([row["features"] for row in cases])[:, indexes]
    z = (x - profile["means"]) / profile["scales"]
    if (limit := profile.get("standardized_limit")) is not None:
        z = np.clip(z, -limit, limit)
    return expit(profile["intercept"] + z @ profile["coefficients"])


def metrics(cases, probabilities):
    if not cases:
        return {"cases": 0}
    w = weights(cases)
    y = np.array([row["correct"] for row in cases], dtype=float)
    p = np.clip(probabilities, 1e-6, 1.0 - 1e-6)
    ece = 0.0
    bins = []
    for i in range(5):
        mask = (p >= i / 5) & (p < (i + 1) / 5)
        if np.any(mask):
            predicted = np.average(p[mask], weights=w[mask])
            observed = np.average(y[mask], weights=w[mask])
            ece += w[mask].sum() * abs(predicted - observed)
            bins.append({"from": i / 5, "to": (i + 1) / 5, "cases": int(mask.sum()),
                         "mean_confidence": float(predicted), "accuracy": float(observed)})
    return {
        "cases": len(cases), "groups": len({row["group"] for row in cases}),
        "families": len({row["family"] for row in cases if row["family"]}),
        "exact_count": int(y.sum()), "accuracy": float(w @ y),
        "mean_confidence": float(w @ p), "brier": float(w @ ((p - y) ** 2)),
        "log_loss": float(-w @ (y * np.log(p) + (1.0 - y) * np.log(1.0 - p))),
        "ece_5": float(ece), "bins": bins,
    }


def fold_key(row, mode):
    if mode == "source" and row["cohort"].startswith("native"):
        return row["source"]
    return row["group"]


def cross_validate(cases, method, penalty, native_share, mode, **standardization):
    folds = defaultdict(list)
    for row in cases:
        number = int.from_bytes(sha256(f"confidence-v1|{fold_key(row, mode)}".encode()).digest()[:4], "big")
        folds[number % FOLDS].append(row)
    evaluated, probabilities = [], []
    for number, held_out in sorted(folds.items()):
        groups = {row["group"] for row in held_out}
        training = [row for other, partition in folds.items() if number != other
                    for row in partition if row["group"] not in groups]
        profile = fit(training, method, penalty, native_share, **standardization)
        evaluated.extend(held_out)
        probabilities.extend(predict(profile, held_out))
    return evaluated, np.array(probabilities)


def report_cohorts(cases, probabilities):
    reports = {"overall": metrics(cases, probabilities)}
    for cohort in sorted({row["cohort"] for row in cases}):
        mask = np.array([row["cohort"] == cohort for row in cases])
        reports[cohort] = metrics([row for row, keep in zip(cases, mask) if keep], probabilities[mask])
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
    from runtime.role_retrieval import product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    context = (ConfidenceContext(catalog, terms, TITLE_FIELDS, DESCRIPTION_FIELDS,
                                  include_inline=config.get("include_inline", False))
               if config.get("include_context") else None)
    archive = read_json(ROOT / config["archive"])["cohorts"]
    excluded = {key for cohort in config["protected"]
                for row in rows(archive[cohort]["panel"]) for key in aliases(row)}
    all_cases = {
        cohort: list(evidence_rows(cohort, archive[cohort], catalog, terms, product_fields, excluded, context))
        for cohort in config["development"]
    }
    profiles, measures, diagnostic_rows = {}, {}, []
    methods = METHODS | CONTEXT_METHODS if context else METHODS
    if context and context.inline is not None:
        methods |= INLINE_METHODS
    if selected_methods := config.get("candidate_methods"):
        methods = {name: methods[name] for name in selected_methods}
    for pool, specification in config["training_pools"].items():
        cases = [row for cohort in specification["cohorts"] for row in all_cases[cohort]]
        native_share = specification.get("native_share")
        for method, columns in methods.items():
            penalties = config["penalties"] if columns else [0.0]
            standardizations = config.get("standardizations", {"": {}}) if columns else {"": {}}
            for label, options in standardizations.items():
                for penalty in penalties:
                    name = "/".join(map(str, (pool, method, penalty, label))).rstrip("/")
                    profiles[name] = fit(cases, method, penalty, native_share, **options)
                    measures[name] = {}
                    for mode in ("group", "source"):
                        evaluated, p = cross_validate(cases, method, penalty, native_share, mode, **options)
                        measures[name][mode] = report_cohorts(evaluated, p)
                        diagnostic_rows.extend({"candidate": name, "fold_mode": mode, **row, "confidence": float(value)}
                                               for row, value in zip(evaluated, p))
    raw = {cohort: report_cohorts(cases, expit(np.array([row["features"][0] for row in cases])))
           for cohort, cases in all_cases.items()}
    output = FOLDER / f"{config['id']}.json"
    report = {
        "catalog": catalog.version, "profiles": profiles, "measures": measures, "raw_choice_softmax": raw,
        "development_issued": {cohort: len(cases) for cohort, cases in all_cases.items()},
        "development_excluded": {cohort: archive[cohort]["decision_metrics"]["issued"] - len(cases)
                                 for cohort, cases in all_cases.items()},
        "trace": persist(output.with_suffix(".jsonl.gz"), diagnostic_rows),
        "seconds": monotonic() - started,
    }
    write_json(output, report)
    update_current(phase="Compared held-out development probabilities, grouped both by product and by supplier",
                   hill_metrics={"confidence profiles": len(profiles), "issued development decisions":
                                 sum(map(len, all_cases.values()))},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
