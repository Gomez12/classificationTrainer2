"""Compare Float32, F16 GGUF, and packaged Q4 on identical diagnostic prompts."""

import argparse
from pathlib import Path
from statistics import fmean, median
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_model import assert_inputs
from teacher import FOLDER, update_current


ARMS = ("float32", "f16", "q4")
PAIRS = (("float32", "f16"), ("float32", "q4"), ("f16", "q4"))


def distance(first, second):
    if first.keys() != second.keys() or not first:
        raise ValueError("The score comparison has unmatched option letters")
    deltas = [first[letter] - second[letter] for letter in first]
    average = fmean(deltas)
    return {
        "max_absolute": max(map(abs, deltas)),
        "max_centered": max(abs(value - average) for value in deltas),
        "centered_rms": fmean((value - average) ** 2 for value in deltas) ** 0.5,
    }


def pair(input_row, variants):
    baseline = variants["float32"]
    for decision in variants.values():
        if any(decision[key] != baseline[key] for key in ("id", "group", "expected", "menu", "choice_locale")):
            raise ValueError("A precision arm changed the frozen input or shortlist")
    observed = {
        name: {key: decision[key] for key in ("answer", "prediction", "status", "seconds")}
        for name, decision in variants.items()
    }
    return {
        "id": baseline["id"], "group": baseline["group"], "expected": baseline["expected"],
        "fixture_language": baseline["fixture_language"], "format": baseline["format"],
        "evidence_scope": input_row.get("scope_evidence") or input_row.get("sampling_role"),
        "variants": observed,
        "differences": {f"{a}-{b}": distance(variants[a]["scores"], variants[b]["scores"]) for a, b in PAIRS},
    }


def summarize(cases):
    decisions, shifts = {}, {}
    for name in ARMS:
        eligible = [row for row in cases if row["expected"]]
        controls = [row for row in cases if not row["expected"]]
        decisions[name] = {
            "exact": sum(row["variants"][name]["prediction"] == row["expected"] for row in eligible),
            "eligible": len(eligible), "controls": len(controls),
            "appropriate_reviews": sum(row["variants"][name]["status"] == "needs_review" for row in controls),
            "median_seconds": median(row["variants"][name]["seconds"] for row in cases),
        }
    for a, b in PAIRS:
        tag = f"{a}-{b}"
        shifts[tag] = {
            "same_path": sum(row["variants"][a]["prediction"] == row["variants"][b]["prediction"] for row in cases),
            "same_raw_winner": sum(row["variants"][a]["answer"] == row["variants"][b]["answer"] for row in cases),
            **{f"median_{key}": median(row["differences"][tag][key] for row in cases)
               for key in ("max_absolute", "max_centered", "centered_rms")},
        }
    return {"articles": len(cases), "decisions": decisions, "score_shifts": shifts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    began = monotonic()
    plan = read_json(ROOT / config["panel"])
    f16 = read_json(ROOT / config["f16_measurement"])
    if f16["backend"]["weight_precision"] != "F16":
        raise ValueError("The diagnostic mismatch comparison expects F16 GGUF")
    reports, trace = {}, []
    for scope, entry in plan["scopes"].items():
        if any(entry["backend"][key] != f16["backend"][key] for key in (
                "engine", "machine", "host", "app_reference_sha256", "native_library_sha256")):
            raise ValueError("The two GGUF arms used different native runtimes")
        variants = {
            "float32": {row["id"]: row for row in rows(entry["float32"]["accepted"])},
            "f16": {row["id"]: row for row in rows(f16["cohorts"][scope]["accepted"])},
            "q4": {row["id"]: row for row in rows(entry["q4"])},
        }
        cases = []
        for row in rows(entry["float32"]["panel"]):
            selected = {name: readings[row["id"]] for name, readings in variants.items()}
            cases.append(pair(row, selected))
        reports[scope] = summarize(cases)
        trace.extend({**case, "scope": scope} for case in cases)
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {
        "overall": summarize(trace), "scopes": reports, "trace": persist(output.with_suffix(".jsonl.gz"), trace),
        "scope": "Diagnostic articles selected to include differences and agreements",
        "new_model_forwards": 0, "seconds": monotonic() - began,
    })
    update_current(phase="Compared centered option score shifts across all three precision paths",
                   hill_metrics={"paired articles": len(trace), "new model forwards": 0},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
