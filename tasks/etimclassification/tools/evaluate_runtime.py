"""Measure the ordinary ETIM inference path and validate its complete outputs."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from hashlib import file_digest
import json
from pathlib import Path
from time import monotonic

from runtime.decisions import ClassSearch, MultiViewClassSearch
from runtime.infer import infer_row
from runtime.dense import HybridSearch
from runtime.model import ChoiceModel, verify_model_files
from tools.compare_search import original_evidence
from tools.prepare_cases import ARTIFACTS, read_rows


def result_is_valid(result, catalog):
    if result["status"] != "classified":
        return result["class_id"] is None and result["features"] == [] and bool(result["reason"])
    if result["class_id"] not in catalog["Class"]:
        return False
    specs = catalog["Class"][result["class_id"]]["features"]
    seen = set()
    for feature in result["features"]:
        code = feature["feature_id"]
        if code not in specs or code in seen or feature.get("unit_id") != specs[code]["unit"]:
            return False
        seen.add(code)
        value = feature["value"]
        kind = catalog["Feature"][code]["type"]
        if kind == "Logical" and type(value) is not bool:
            return False
        if kind == "Numeric" and type(value) not in {int, float}:
            return False
        if kind == "Alphanumeric" and value not in specs[code]["values"]:
            return False
        if kind == "Range" and (not isinstance(value, list) or len(value) != 2
                                or not all(type(item) in {int, float} for item in value) or value[0] > value[1]):
            return False
    return True


def checked_panel(spec):
    with (ARTIFACTS / (spec["name"] + ".jsonl")).open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError("A frozen evaluation panel changed")
    cases = read_rows(spec["name"] + ".jsonl")
    features = defaultdict(dict)
    identity = lambda row: (row["id"], row["version"], row["locale"])
    for row in cases:
        if row["kind"] == "feature" and row["target"] is not None:
            features[identity(row)][row["feature_id"]] = row["target"]
    return [{**row, "evidence": original_evidence(row), "features_expected": features[identity(row)]}
            for row in cases if row["kind"] == "class"]


def summary(rows, results, catalogs):
    counts = Counter()
    group_hits = defaultdict(list)
    for row, result in zip(rows, results, strict=True):
        version = row["version"]
        valid = result_is_valid(result, catalogs[version])
        class_match = result["class_id"] == row["class_id"]
        group_hits[row["group_id"]].append(class_match)
        counts.update(cases=1, valid=valid, correct=class_match, abstained=result["status"] == "abstained",
                      offered=row["class_id"] in row.get("measured_menu", ()))
        expected = row["features_expected"]
        predicted = {feature["feature_id"]: feature["value"] for feature in result["features"]}
        counts["expected_features"] += len(expected)
        counts["populated_features"] += len(predicted)
        if class_match:
            hits = sum(code in predicted and predicted[code] == value for code, value in expected.items())
            counts["matched_features"] += hits
            counts["expected_given_correct_class"] += len(expected)
            counts["features_on_reviewed_codes"] += sum(code in expected for code in predicted)
    counts["groups"] = len(group_hits)
    counts["group_weighted_accuracy"] = (sum(sum(hits) / len(hits) for hits in group_hits.values())
                                         / len(group_hits))
    counts["precision_on_reviewed_codes"] = (counts["matched_features"] / counts["features_on_reviewed_codes"]
                                             if counts["features_on_reviewed_codes"] else None)
    counts["recall_on_reviewed_codes"] = (counts["matched_features"] / counts["expected_features"]
                                          if counts["expected_features"] else None)
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = json.loads(parser.parse_args().config.read_text())
    catalogs = json.loads((ARTIFACTS / "catalogs.json").read_text())
    ref = config["models"][0]
    model_path = Path("../..") / ref["download_path"]
    verify_model_files(model_path, ref["files"])
    model = ChoiceModel(model_path, Path("../..") / config["adapter"])
    if config.get("feature_adapter"):
        model.load_feature_adapter(Path("../..") / config["feature_adapter"])
    if config["search"] == "dense_fusion":
        index = HybridSearch(catalogs, ChoiceModel(model_path, Path("../..") / config["dense_adapter"]))
    elif config["search"] == "original":
        index = ClassSearch(catalogs, [])
    else:
        index = MultiViewClassSearch(catalogs)
    started = monotonic()
    output = {}
    menus = {}
    for spec in config["panels"]:
        rows = checked_panel(spec)
        terms = [""] * len(rows)
        if config["search"] in {"normalized", "dense_fusion"}:
            terms = []
            for index_start in range(0, len(rows), 24):
                terms.extend(model.search_terms([row["evidence"] for row in rows[index_start:index_start + 24]]))
        for row, term in zip(rows, terms, strict=True):
            key = row["version"], row["evidence"], term
            if key not in menus:
                if config["search"] in {"normalized", "dense_fusion"}:
                    menus[key] = index.lookup(row["version"], row["evidence"], term)
                else:
                    menus[key] = index.lookup(row["version"], row["evidence"])
            row["measured_menu"] = menus[key]
        panel = {}
        for arm in ("base", "adapter"):
            context = model.model.disable_adapter() if arm == "base" else nullcontext()
            results = []
            measured = monotonic()
            with context:
                for row, term in zip(rows, terms, strict=True):
                    product = {"product_id": row["id"], "source": row["source"], "ordinal": 1,
                               "evidence": {row["locale"]: row["evidence"]}}
                    result = infer_row(product, row["version"], catalogs, index, model,
                                       config["class_margin"], config["feature_margin"], config["search"],
                                       config["class_unknown_bias"], config["class_rank_prior"], term,
                                       bool(config.get("feature_adapter")) and arm == "adapter",
                                       catalog_options=row["measured_menu"])
                    results.append(result)
            by_release = {}
            for release in sorted({row["version"] for row in rows}):
                selection = [(row, res) for row, res in zip(rows, results, strict=True) if row["version"] == release]
                by_release[release] = summary(*map(list, zip(*selection, strict=True)), catalogs)
            panel[arm] = {"overall": summary(rows, results, catalogs), "by_release": by_release,
                          "seconds": monotonic() - measured, "results": results}
        output[spec["name"]] = panel
        print(spec["name"], {arm: arm_data["overall"] for arm, arm_data in panel.items()}, flush=True)
        out = {"cases": sum(pair["base"]["overall"]["cases"] for pair in output.values()),
               "seconds": monotonic() - started, "panels": output,
               "complete": len(output) == len(config["panels"])}
        out["paired_cases_per_minute"] = out["cases"] * 60 / out["seconds"]
        destination = ARTIFACTS / (config["id"] + ".json")
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(out, ensure_ascii=True, indent=2) + "\n")
        temporary.replace(destination)



if __name__ == "__main__":
    main()
