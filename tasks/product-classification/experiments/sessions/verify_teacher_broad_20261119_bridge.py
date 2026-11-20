"""Join verified broad native comparisons without measuring unchanged French cases again."""
import argparse
import json
from collections import Counter
from pathlib import Path

from framework.methodology.state import digest, read_json, write_json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--french-only", action="store_true")
args = parser.parse_args()
task = Path("tasks/product-classification")
session = "teacher-broad-20261119"
archive = read_json(task / "experiments/evaluations" / f"{session}.json")
numbers = (81, 88) if args.french_only else (81, 88, 89)
runs = {row["round"]: row for row in archive["rounds"] if row["round"] in numbers}
configs = {
    n: read_json(task / "experiments/configs" / f"{session}-{n:02}.json")
    for n in numbers
}
for key in ("catalog_version", "models", "sample_seed", "python_hash_seed", "configuration_version", "arm_policies"):
    assert all(configs[n][key] == configs[81][key] for n in numbers)
for name, sha256 in configs[81]["implementations"].items():
    if name in {"tools/breadth_trial.py", "tools/sample_variant_eligibility.py"}:
        continue
    assert all(configs[n]["implementations"][name] == sha256 for n in numbers)

for n in numbers:
    assert runs[n]["status"] == "measured" and runs[n]["device"] == "mps"
    assert digest(Path(runs[n]["diagnostics"]["path"])) == runs[n]["diagnostics"]["sha256"]
assert runs[81]["challenger_bundle"] == runs[88]["standalone_bundle"]
if 89 in numbers:
    assert runs[81]["standalone_bundle"] == runs[89]["standalone_bundle"]
    assert runs[88]["challenger_bundle"] == runs[89]["challenger_bundle"]


def selected(number, side, name):
    path = Path(runs[number]["diagnostics"]["path"])
    rows = [
        record for record in map(json.loads, path.open())
        if record["method"] == side and record["suite"] == name
    ]
    indexed = {row["id"]: row for row in rows}
    panel = runs[number]["panels"][name]
    assert len(indexed) == len(rows) == panel["paired"] == panel["target"]
    return indexed

def matched(rows, other, keys):
    assert rows.keys() == other.keys()
    for article in rows:
        assert all(rows[article][key] == other[article][key] for key in keys), article

def outcomes(rows):
    total = Counter(records=len(rows))
    for row in rows.values():
        if row["validation_status"] == "unresolved":
            total["unresolved"] += 1
        elif row["expected"]:
            total["eligible"] += 1
            total["eligible_classified"] += row["status"] == "classified"
            total["correct"] += row["prediction"] == row["expected"]
        else:
            total["review_controls"] += 1
            total["appropriate_reviews"] += row["status"] == "needs_review"
    return dict(total)

panels = {}
label_keys = ("expected", "group", "validation_status")
decision_keys = (*label_keys, "prediction", "status", "candidates")
for name in ("french_volume_native", "french_stratified_native"):
    assert configs[81]["panels"][name] == configs[88]["panels"][name]
    middle_first = selected(81, "challenger", name)
    middle_second = selected(88, "reference", name)
    matched(middle_first, middle_second, decision_keys)
    older = selected(81, "reference", name)
    latest = selected(88, "challenger", name)
    matched(older, latest, label_keys)
    panels[name] = {"reference": outcomes(older), "challenger": outcomes(latest), "source_runs": [81, 88]}
if 89 in numbers:
    for name in ("english_archive_native", "makita_wide_native"):
        assert configs[81]["panels"][name] == configs[89]["panels"][name]
        older = selected(89, "reference", name)
        matched(selected(81, "reference", name), older, decision_keys)
        latest = selected(89, "challenger", name)
        matched(older, latest, label_keys)
        panels[name] = {"reference": outcomes(older), "challenger": outcomes(latest), "source_runs": [89]}
totals = {
    side: dict(sum((Counter(panel[side]) for panel in panels.values()), Counter()))
    for side in ("reference", "challenger")
}
print(totals)
if not args.french_only:
    result = {
        "session": session,
        "evidence": "Broadly sampled native articles with provisional Teacher references",
        "reference": runs[81]["standalone_bundle"],
        "challenger": runs[89]["challenger_bundle"],
        "panels": panels,
        "totals": totals,
        "diagnostics_by_run": {str(n): runs[n]["diagnostics"] for n in numbers},
        "method": [
            "The 167 French records are joined across runs 81 and 88 using the measured, immutable intermediate release.",
            "The join requires identical dataset, model, catalog, policy, device and seed, plus per-record product groups, labels, candidates, output statuses and predicted paths for the shared arm.",
            "Between those runs the evaluation-only source diffs registered the cutting-tool plugin and a sampling selector. Neither is active in the shared sealed arm.",
            "The 38 English and Makita records were freshly paired in run 89. Their repeated baseline outcomes were checked against run 81.",
            "Unresolved references are kept outside exact and coverage denominators. The panels are purposive and do not imply a population estimate.",
        ],
    }
    write_json(task / "experiments/evaluations" / f"{session}-matched-bridge.json", result)
