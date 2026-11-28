"""Compare a confidence-only supplier text view on unchanged CPU decisions."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import expit, metrics, rows
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence import ConfidenceProfile
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_context import ConfidenceContext
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_features import features, log_odds
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_pasted_supplier import confidence_evidence
from teacher import FOLDER, RELEASE, update_current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
    from runtime.role_retrieval import product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    context = ConfidenceContext(catalog, terms, TITLE_FIELDS, DESCRIPTION_FIELDS, include_inline=True)
    artifact = read_json(ROOT / config["profile"])
    profile = ConfidenceProfile.from_dict(artifact["id"], artifact["profile"])
    comparisons, reports = [], {}
    for cohort, credential in config["scopes"].items():
        score_doc = read_json(ROOT / credential)
        panel = {row["id"]: row for row in rows(score_doc["panel"])}
        result = []
        for row in rows(score_doc["accepted"]):
            if not row["prediction"]:
                continue
            original = panel[row["id"]]["evidence"]
            revised = confidence_evidence(original, terms)
            base = features(original, row["menu"], row["scores"], row["answer"], catalog, terms, product_fields, context)
            new = features(revised, row["menu"], row["scores"], row["answer"], catalog, terms, product_fields, context)
            if profile.probability(base) != row["confidence"]:
                raise ValueError("The captured probability is from a different active profile")
            result.append({
                "id": row["id"], "group": row["group"], "cohort": cohort,
                "family": row["expected"].rpartition("/")[0] if row["expected"] else None,
                "slice": panel[row["id"]]["cohort"], "prediction": row["prediction"], "expected": row["expected"],
                "correct": row["prediction"] == row["expected"], "base": row["confidence"],
                "projection": profile.probability(new), "raw": float(expit(log_odds(row["scores"], row["answer"]))),
                "fields_recovered": original != revised,
            })
        for name, subset in ((cohort, result), (f"{cohort}-preserved",
                              [row for row in result if row["slice"] != "original-clipped"]),
                             (f"{cohort}-clipped", [row for row in result if row["slice"] == "original-clipped"])):
            if subset:
                reports[name] = {key: metrics(subset, [row[key] for row in subset])
                                 for key in ("raw", "base", "projection")}
                reports[name]["recovered"] = sum(row["fields_recovered"] for row in subset)
                reports[name]["slices"] = Counter(row["slice"] for row in subset)
        comparisons.extend(result)
    output = FOLDER / f"{config['id']}.json"
    report = {"catalog": catalog.version, "profile": profile.identifier, "reports": reports,
              "issued_pairs": len(comparisons), "new_model_forwards": 0,
              "trace": persist(output.with_suffix(".jsonl.gz"), comparisons), "seconds": monotonic() - started}
    write_json(output, report)
    update_current(phase="Compared recovered supplier form fields using identical model decisions",
                   hill_metrics={"matched probabilities": len(comparisons)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
