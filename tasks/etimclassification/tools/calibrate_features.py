"""Inspect evidence overfill on the fixed synthetic development products."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import monotonic

from runtime.dense import HybridSearch
from runtime.infer import infer_row
from runtime.model import ChoiceModel, verify_model_files
from tools.evaluate_runtime import checked_panel, result_is_valid
from tools.prepare_cases import ARTIFACTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    cfg = json.loads(parser.parse_args().config.read_text())
    path = Path("../..") / cfg["models"][0]["download_path"]
    verify_model_files(path, cfg["models"][0]["files"])
    model = ChoiceModel(path, Path("../..") / cfg["adapter"])
    if cfg.get("feature_adapter"):
        model.load_feature_adapter(Path("../..") / cfg["feature_adapter"])
    catalogs = json.loads((ARTIFACTS / "catalogs.json").read_text())
    index = HybridSearch(catalogs, ChoiceModel(path, Path("../..") / cfg["dense_adapter"]))
    cases = checked_panel(cfg["panels"][0])
    translated = []
    time_start = monotonic()
    for offset in range(0, len(cases), 24):
        translated.extend(model.search_terms([row["evidence"] for row in cases[offset:offset+24]]))
    measurements = []
    for row, term in zip(cases, translated, strict=True):
        product = {"product_id": row["id"], "source": row["source"], "ordinal": 1,
                   "evidence": {row["locale"]: row["evidence"]}}
        scores = {}
        outcome = infer_row(product, row["version"], catalogs, index, model, cfg["class_margin"],
                            min(cfg["feature_margins"]), "dense_fusion", 0, cfg["class_rank_prior"],
                            term, bool(cfg.get("feature_adapter")), scores)
        measurements.append((row, outcome, scores))

    results = {}
    for threshold in cfg["feature_margins"]:
        counts = Counter()
        diagnostics = []
        for row, outcome, scores in measurements:
            expected = row["features_expected"]
            predictions = {feature["feature_id"]: feature["value"] for feature in outcome["features"]
                           if scores[feature["feature_id"]] >= threshold}
            class_ok = outcome["class_id"] == row["class_id"]
            counts.update(cases=1, classes=class_ok, filled=len(predictions), target=len(expected),
                          valid=result_is_valid(outcome, catalogs[row["version"]]))
            hits = sum(code in predictions and predictions[code] == value for code, value in expected.items()) if class_ok else 0
            counts["matched"] += hits
            if hits != len(expected) or hits != len(predictions):
                diagnostics.append({"evidence": row["evidence"], "version": row["version"],
                                    "expected": expected, "predicted": predictions, "correct_class": class_ok})
        results[str(threshold)] = {**counts, "strict_precision": counts["matched"] / max(1, counts["filled"]),
                                   "strict_recall": counts["matched"] / max(1, counts["target"]),
                                   "diagnostics": diagnostics}
        print(threshold, {k:v for k,v in results[str(threshold)].items() if k != "diagnostics"}, flush=True)
    report = {"cases": len(cases), "seconds": monotonic() - time_start, "thresholds": results}
    (ARTIFACTS / (cfg["id"] + ".json")).write_text(json.dumps(report, ensure_ascii=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
