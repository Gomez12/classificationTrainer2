"""Publish matched native evidence spanning the earlier and recent supplier packages."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import fmean

from framework.methodology.state import ROOT, digest, read_json, write_json


TASK = Path(__file__).resolve().parents[2]
EXPERIMENTS = TASK / "experiments"
SESSION = "teacher-six-hour-20261120"
EARLIER_PANELS = ("french_volume_native", "french_stratified_native", "english_archive_native", "makita_wide_native")
ADDITIONAL_PANELS = ("jeans_cross_format_native", "workwear_cross_format_native",
                     "fasteners_cross_format_native", "bar_cross_format_native")
COMPARISONS = {
    "article-series": {
        "panels": {13: ("dutch_table_frozen_native",), 14: EARLIER_PANELS},
        "output": f"{SESSION}-matched-native.json",
        "previous": "teacher-broad-20261119-matched-bridge.json",
    },
    "article-context": {
        "panels": {27: ("dutch_table_frozen_native",), 28: EARLIER_PANELS},
        "output": f"{SESSION}-matched-article-context.json",
        "previous": f"{SESSION}-matched-native.json",
    },
    "cross-format": {
        "panels": {27: ("dutch_table_frozen_native",), 28: EARLIER_PANELS, 29: ADDITIONAL_PANELS},
        "output": f"{SESSION}-matched-cross-format.json",
        "previous": f"{SESSION}-matched-article-context.json",
        "group_weighted": True,
    },
}
ARMS = ("reference", "challenger")
CONTEXT = ("catalog_version", "models", "configuration_version", "python_hash_seed", "arm_policies", "implementations")
FIELDS = ("records", "eligible", "eligible_classified", "correct", "unresolved", "review_controls", "appropriate_reviews")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def panel_counts(rows, catalog):
    totals = Counter(dict.fromkeys(FIELDS, 0))
    totals["records"] = len(rows)
    for row in rows.values():
        prediction = row["prediction"]
        status = row["status"]
        require(status in {"classified", "needs_review"} and (status == "classified") == bool(prediction),
                "Native outcome violates the expected status contract")
        require(not prediction or prediction in catalog, "Classification is outside the official leaf catalog")
        kind = row["validation_status"]
        if kind == "provisional_exact":
            require(row["expected"] in catalog, "Provisional reference is outside the official leaf catalog")
            totals["eligible"] += 1
            totals["eligible_classified"] += status == "classified"
            totals["correct"] += prediction == row["expected"]
        elif kind == "insufficient":
            totals["review_controls"] += 1
            totals["appropriate_reviews"] += status == "needs_review"
        elif kind == "unresolved":
            totals["unresolved"] += 1
        else:
            raise ValueError(f"Unsupported native reference status: {kind}")
    return dict(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", choices=COMPARISONS, default="article-series")
    args = parser.parse_args()
    profile = COMPARISONS[args.comparison]
    required = profile["panels"]
    evaluation = read_json(EXPERIMENTS / "evaluations" / f"{SESSION}.json")
    runs = {run["round"]: run for run in evaluation["rounds"] if run["round"] in required}
    configs = {number: read_json(EXPERIMENTS / "configs" / f"{SESSION}-{number:02}.json") for number in required}
    earlier = min(required)
    baseline, candidate = (runs[earlier][field] for field in ("standalone_bundle", "challenger_bundle"))
    require(all(configs[earlier][key] == configs[number][key] for number in required for key in CONTEXT),
            "Paired experiment settings differ")
    for arm, artifact in zip(ARMS, (baseline, candidate)):
        require(digest(ROOT / artifact["path"] / "manifest.json") == artifact["manifest_sha256"],
                f"The {arm} package changed")
    version = configs[earlier]["catalog_version"]
    with gzip.open(TASK / "references/catalogs" / f"{version}.json.gz", "rt", encoding="utf-8") as source:
        leaves = {path for path in json.load(source)["nodes"] if path.count("/") == 3}

    panels = {}
    groups_seen = set()
    evaluation_groups = set()
    exact_by_group = {arm: defaultdict(list) for arm in ARMS}
    source_fingerprints = set()
    for number, names in required.items():
        run = runs[number]
        require(run["status"] in {"measured", "partial"} and run["device"] == "mps" and run.get("teacher_review"),
                f"Run {number} needs a completed Teacher review")
        require((run["standalone_bundle"], run["challenger_bundle"]) == (baseline, candidate),
                f"Run {number} used a different package")
        trace = ROOT / run["diagnostics"]["path"]
        require(digest(trace) == run["diagnostics"]["sha256"], f"Diagnostic fingerprint changed for run {number}")
        rows = defaultdict(dict)
        with trace.open(encoding="utf-8") as source:
            for line in source:
                record = json.loads(line)
                suite = record["suite"]
                if suite not in names:
                    continue
                arm = record["method"]
                require(arm in ARMS and not record["recorded_reference"], f"Non-fresh prediction in {suite}")
                identity = record["id"]
                require(identity not in rows[suite, arm], f"Duplicate evaluation article in {suite}")
                rows[suite, arm][identity] = record
        for suite in names:
            control = configs[number]["panels"][suite]["native_review"]
            file = EXPERIMENTS / "candidates/native" / control["file"]
            require(digest(file) == control["sha256"], f"Native review fingerprint changed in {suite}")
            review = read_json(file)
            source_fingerprints.add(review["source_sha256"])
            expected = review["records"]
            panel = run["panels"][suite]
            require(panel["paired"] == panel["target"] == len(expected), f"Missing native pairs in {suite}")
            for arm in ARMS:
                arm_rows = rows[suite, arm]
                require(arm_rows.keys() == expected.keys(), f"Paired native article locators differ in {suite}")
                for key, row in arm_rows.items():
                    label = expected[key]
                    require(all(row[field] == label[field] for field in ("validation_status", "expected"))
                            and row["group"] == label.get("evaluation_group", label["group_sha256"]),
                            f"Native outcome has a different reference in {suite}")
                    evaluation_groups.add(row["group"])
                    if row["validation_status"] == "provisional_exact":
                        exact_by_group[arm][row["group"]].append(row["prediction"] == row["expected"])
            groups = {label["group_sha256"] for label in expected.values()}
            require(len(groups) == len(expected) and not groups_seen.intersection(groups),
                    f"Repeated source article groups in {suite}")
            groups_seen.update(groups)
            panels[suite] = {
                **{arm: panel_counts(rows[suite, arm], leaves) for arm in ARMS},
                "source_runs": [number],
                "native_review_sha256": control["sha256"],
                "source_sha256": review["source_sha256"],
                "label": panel["label"],
            }
            if run["status"] == "partial":
                panels[suite]["source_run_status"] = "Native panel complete within a partially measured run"
    totals = {
        arm: {field: sum(result[arm][field] for result in panels.values()) for field in FIELDS}
        for arm in ARMS
    }
    location = EXPERIMENTS / "evaluations" / profile["output"]
    extended = {}
    if profile.get("group_weighted"):
        require(exact_by_group["reference"].keys() == exact_by_group["challenger"].keys(),
                "Group-weighted evaluation needs the same provisionally labeled groups")
        extended = {"sources": len(source_fingerprints), "evaluation_groups": len(evaluation_groups),
                    "eligible_evaluation_groups": len(exact_by_group["reference"]),
                    "group_weighted_exact": {
                        arm: fmean(fmean(results) for results in exact_by_group[arm].values()) for arm in ARMS
                    }}
    write_json(location, {
        "session": SESSION,
        "evidence": "Matched supplier article groups with provisional Teacher references",
        "reference": baseline, "challenger": candidate, "panels": panels, "totals": totals,
        **extended,
        "previous_comparison": f"experiments/evaluations/{profile['previous']}",
        "diagnostics_by_run": {str(number): run["diagnostics"] for number, run in runs.items()},
        "method": [
            "Both sealed packages produced fresh predictions for the same article in every pair.",
            ("Each panel uses a frozen supplier review. Raw group keys are disjoint across the sampled panels."
             if extended else
             "Each panel uses a frozen supplier review. Exact raw group keys are disjoint across the five panels."),
            "The reports separate unresolved references from eligible products and insufficient-information controls.",
            "The purposive sample measures these article groups and does not estimate population accuracy.",
        ],
    })
    print(location)
    print(totals)


if __name__ == "__main__":
    main()
