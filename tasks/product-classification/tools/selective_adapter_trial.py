"""Replay matched choice decisions to audit selective use of an adapted scorer."""

import argparse
from collections import Counter
from itertools import chain
from pathlib import Path
from time import monotonic

from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from long_trial import TASK, page


def outcome(row, prediction):
    expected = row["expected"]
    known = row.get("validation_status") != "unresolved"
    eligible = bool(expected)
    return {
        "eligible": eligible, "exact": eligible and prediction == expected,
        "wrong": eligible and bool(prediction) and prediction != expected,
        "appropriate_reviews": known and not expected and not prediction,
        "review_controls": known and not expected, "unresolved_issued": not known and bool(prediction),
    }


def pairs(source, spec):
    previous = identifier(source["session"])
    number = source["round"]
    archive = read_json(TASK / f"experiments/evaluations/{previous}.json")
    if archive["status"] != "completed":
        raise ValueError("Replay requires a completed source session")
    run = next(row for row in archive["rounds"] if row["round"] == number)
    if run["status"] != "measured" or run["reference"]["manifest_sha256"] != spec["reference"]["manifest_sha256"]:
        raise ValueError("Source comparison has a different sealed reference")
    trace = run["diagnostics"]
    path = (ROOT / trace["path"]).resolve()
    if not path.is_relative_to(ROOT / ".artifacts" / previous) or not digest(path) == trace["sha256"] == source["sha256"]:
        raise ValueError("Archived trace changed")
    grouped = {}
    for row in read_jsonl(path):
        if row["suite"] not in source["panels"] or row["method"] not in {"reference", source["adapter_arm"]}:
            continue
        key = row["suite"], row["id"]
        methods = grouped.setdefault(key, {})
        if row["method"] in methods:
            raise ValueError("Duplicate method result")
        methods[row["method"]] = row
    expected_count = sum(run["panels"][panel]["target"] for panel in source["panels"])
    if len(grouped) != expected_count:
        raise ValueError("Archived paired scope is incomplete")
    for record in grouped.values():
        base, adapted = (record[arm] for arm in ("reference", source["adapter_arm"]))
        if (len(record) != 2 or any(base[k] != adapted[k] for k in ("expected", "group", "candidates", "validation_status"))):
            raise ValueError("Cases must share a reference label, group and ordered options")
        yield base, adapted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    start = monotonic()
    folder = args.spec.parent
    archive = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    result = {"round": spec["round"], "hypothesis": spec["hypothesis"], "status": "running",
              "updated_at": now(), "metrics": {}, "device": "cpu", "selective_adapter": {}}
    private = folder / f"diagnostics-{spec['round']:02}.jsonl"
    diagnostics = []
    for scope, sources in spec["development_traces"].items():
        if monotonic() >= args.deadline - 10:
            raise TimeoutError("Insufficient time to finish all development scopes")
        rows = list(chain.from_iterable(pairs(source, spec) for source in sources))
        distinct_groups = {base["group"] for base, _ in rows}
        if len(distinct_groups) != len(rows):
            raise ValueError("Development comparisons must represent different raw groups")
        methods = {name: Counter() for name in ("base", "adapter", "adapter_on_review")}
        methods.update({f"review_margin_{threshold:g}": Counter() for threshold in spec["margins"]})
        routes = Counter()
        for base, adapted in rows:
            prior, alternate = base["prediction"], adapted["prediction"]
            rescue = base["status"] == "needs_review" and adapted["status"] == "classified"
            if prior and prior != alternate:
                routes["changed_issued_labels"] += 1
            if rescue:
                expected = base["expected"]
                kind = "exact" if alternate == expected else "wrong" if expected else base.get("validation_status") or "review"
                routes[f"rescued_{kind}"] += 1
                diagnostics.append({"scope": scope, "suite": base["suite"], "id": base["id"], "expected": expected,
                                    "alternate": alternate, "margin": adapted["margin"], "kind": kind})
            methods["base"].update(outcome(base, prior))
            methods["adapter"].update(outcome(base, alternate))
            methods["adapter_on_review"].update(outcome(base, alternate if rescue else prior))
            for threshold in spec["margins"]:
                accept = rescue and adapted["margin"] is not None and adapted["margin"] >= threshold
                methods[f"review_margin_{threshold:g}"].update(outcome(base, alternate if accept else prior))
        result["selective_adapter"][scope] = {
            "records": len(rows), "groups": len(distinct_groups), "routes": routes, "methods": methods,
        }
    import json
    with private.open("x", encoding="utf-8") as stream:
        for row in diagnostics:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    result.update(status="measured", updated_at=now(), elapsed_seconds=round(monotonic() - start, 3),
                  phase="Compared fixed policies on previously scored development cases", release_eligible=False)
    write_json(folder / f"result-{spec['round']:02}.json", result)
    page(report, archive, result)


if __name__ == "__main__":
    main()
