"""Inspect the signed probability inputs behind low exact and high wrong forecasts."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import expit, rows
from hill_datanorm_score_compare import choice_status
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference, product_fields, terms
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_context import ConfidenceContext
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_features import FEATURES, features, log_odds
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_pasted_supplier import confidence_evidence
from teacher import FOLDER, update_current

from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS


def logit_terms(profile, observed):
    contributions = {}
    for index, mean, scale, coefficient in zip(profile.indices, profile.means, profile.scales, profile.coefficients,
                                                strict=True):
        standardized = (observed[index] - mean) / scale
        if (limit := profile.standardized_limit) is not None:
            standardized = max(-limit, min(limit, standardized))
        contributions[FEATURES[index]] = standardized * coefficient
    return contributions


def audit(config, catalog, profile):
    context = ConfidenceContext(catalog, terms, TITLE_FIELDS, DESCRIPTION_FIELDS, include_inline=profile.requires_inline)
    counts, samples = defaultdict(Counter), defaultdict(list)
    for name, location in config["receipts"].items():
        archive = read_json(ROOT / location)
        if archive["catalog"] != catalog.version or archive["confidence_profile"] != profile.identifier:
            raise ValueError("A forecast came from a different catalog or confidence profile")
        source = {row["id"]: row for row in rows(archive["panel"])}
        for score in rows(archive["accepted"]):
            original = source[score["id"]]
            if any(score[key] != original[key] for key in ("group", "expected", "menu", "language")):
                raise ValueError("The archived forecast belongs to a different source view")
            if score["prediction"] is None:
                counts[name]["review"] += 1
                continue
            value = score["confidence"]
            status = choice_status(original, score["prediction"]) if name in config["partial_scopes"] else (
                "exact" if score["prediction"] == original["expected"] else "known_wrong")
            counts[name][status] += 1
            low = status == "exact" and value < 0.2
            high = status == "known_wrong" and value >= 0.8
            if not (low or high):
                continue
            evidence = original["evidence"]
            if profile.pasted_supplier_fields:
                evidence = confidence_evidence(evidence, terms)
            observed = features(evidence, score["menu"], score["scores"], score["answer"], catalog, terms,
                                product_fields, context)
            factors = logit_terms(profile, observed)
            reconstructed = round(float(expit(profile.intercept + sum(factors.values()))), 4)
            if value != profile.probability(observed) or value != reconstructed:
                raise ValueError("The recorded forecast could not be reproduced from its fitted coefficients")
            bucket = "low_exact" if low else "high_wrong"
            counts[name][bucket] += 1
            samples[name, bucket].append({"id": score["id"], "expected": original["expected"],
                "issued_path": score["prediction"], "probability": value,
                "raw_choice_softmax": float(expit(log_odds(score["scores"], score["answer"]))),
                "language": original["language"], "format": original["format"], "terms": factors})
    groups = {}
    for (name, bucket), cases in samples.items():
        summary = {term: median(row["terms"][term] for row in cases) for term in cases[0]["terms"]}
        groups[f"{name}/{bucket}"] = {"cases": len(cases), "median_logit_terms": summary, "records": cases}
    return counts, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    _, _, catalog, _, _, profile = load_reference("cpu")
    counts, groups = audit(config, catalog, profile)
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"catalog": catalog.version, "confidence_profile": profile.identifier,
                        "intercept": profile.intercept, "counts": counts, "groups": groups,
                        "new_model_forwards": 0, "seconds": monotonic() - started})
    update_current(phase="Reproduced the probability input effects on the inspected forecast errors",
                   hill_metrics={"independent scored source panels": len(counts), "error strata": len(groups)}, device="cpu",
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
