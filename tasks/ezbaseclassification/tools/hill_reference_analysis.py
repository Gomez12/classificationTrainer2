"""Evaluate exact choices and abstention on matched product/reference contrasts."""

from collections import defaultdict
import json

from baseline import summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest


def read_trace(descriptor, arm):
    path = ROOT / descriptor["path"]
    if digest(path) != descriptor["sha256"]:
        raise ValueError("The model trace differs from the registered artifact")
    with path.open(encoding="utf-8") as stream:
        results = [json.loads(line)[arm] for line in stream]
    indexed = {row["id"]: row for row in results}
    if len(indexed) != len(results):
        raise ValueError("Repeated product in the model trace")
    return indexed


def measure(panel, predictions, *, require_complete=True):
    samples = {row["id"]: row for row in normalized_rows(panel)}
    if not predictions.keys() <= samples.keys() or require_complete and samples.keys() != predictions.keys():
        raise ValueError("The scored identities differ from the reference contrast")
    scenarios = defaultdict(list)
    groups = defaultdict(dict)
    other_choices = defaultdict(int)
    for identity, row in predictions.items():
        sample = samples[identity]
        if (row["group"], row["expected"]) != (sample["group"], sample["expected"]):
            raise ValueError("A prediction refers to a different article")
        scenario = sample["scenario"]
        scenarios[scenario].append(row)
        groups[row["group"]][scenario] = row
        other_choices[scenario] += row["prediction"] == sample["other_leaf"]
    summary = {scenario: summarize(rows) | {"reference_only_selected": other_choices[scenario]}
               for scenario, rows in scenarios.items()}
    paired = [cases for cases in groups.values() if {"clean", "reference_first"} <= cases.keys()]
    affected = [cases for cases in paired if cases["clean"]["prediction"] != cases["reference_first"]["prediction"]]
    return {
        "scenarios": summary,
        "paired_families": len(paired),
        "changed_by_reference": len(affected),
        "correct_to_reference_only": sum(cases["clean"]["prediction"] == cases["clean"]["expected"]
                                         and cases["reference_first"]["prediction"] ==
                                         samples[cases["reference_first"]["id"]]["other_leaf"]
                                         for cases in paired),
        "examples": [{"id": cases["reference_first"]["id"], "evidence": samples[cases["reference_first"]["id"]]["evidence"],
                      "expected": cases["clean"]["expected"], "without_reference": cases["clean"]["prediction"],
                      "with_reference": cases["reference_first"]["prediction"]}
                     for cases in affected[:8]],
    }
