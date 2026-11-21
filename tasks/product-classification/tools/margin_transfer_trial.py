"""Transfer one previously chosen semantic margin to disjoint measured source panels."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import monotonic

from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page


def outcomes(row, status, prediction):
    expected = row["expected"]
    return {"records": 1, "eligible": bool(expected), "exact": bool(expected and prediction == expected),
            "wrong": bool(expected and prediction and prediction != expected),
            "unresolved_issued": row["validation_status"] == "unresolved" and status == "classified",
            "appropriate_review": row["validation_status"] == "insufficient" and status == "needs_review"}


def failure_stage(row):
    expected = row["expected"]
    if not expected:
        return row["validation_status"]
    if row["prediction"] == expected:
        return "exact"
    if row["model_seconds"] is None:
        return "before_model_choice"
    candidates = row["candidates"]
    if expected in candidates:
        return "exact_candidate_not_selected"
    family = expected.rsplit("/", 1)[0]
    if any(path.rsplit("/", 1)[0] == family for path in candidates):
        return "same_family_without_expected_leaf"
    return "missing_expected_family"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    archive = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running",
              "started_at": now(), "device": "cpu", "metrics": {}, "margin_transfer": {}}

    def publish(phase):
        result.update(phase=phase, updated_at=now())
        write_json(folder / f"result-{number:02}.json", result)
        page(report, archive, result)

    publish("Verifying independent archived semantic decisions")
    bundle = ROOT / ".artifacts/releases/product-classification" / spec["bundle"]
    verify(bundle)
    manifest = digest(bundle / "manifest.json")
    if manifest != spec["reference"]["manifest_sha256"]:
        raise ValueError("The margin reference package changed")
    original = read_json(bundle / "resources/policy.json")["minimum_model_margin"]
    threshold = spec["proposed_margin"]
    if not original < threshold < 3:
        raise ValueError("Expected a conservative increase from the deployed score threshold")
    runs = {run["round"]: run for run in archive["rounds"]}
    observed = set()
    groups = set()
    stages = result["failure_stages"] = Counter()
    by_suite = result["failure_stages_by_suite"] = {}
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for source in spec["source_traces"]:
            run = runs[source["round"]]
            arm = source["arm"]
            key = {"reference": "standalone_bundle", "challenger": "challenger_bundle"}[arm]
            receipt = run["diagnostics"]
            path = (ROOT / receipt["path"]).resolve()
            if (run["status"] != "measured" or not run.get("teacher_review")
                    or run[key]["manifest_sha256"] != manifest or receipt["sha256"] != source["sha256"]
                    or not path.is_relative_to(folder.resolve()) or digest(path) != source["sha256"]):
                raise ValueError("A transfer panel's fresh recorded reference changed")
            prior_config = TASK / f"experiments/configs/{spec['session']}-{source['round']:02}.json"
            config = read_json(prior_config)
            if config["arm_policies"][arm] != {"retrieval_mode": "baseline"}:
                raise ValueError("Transfer requires the original untouched release policy")
            for row in read_jsonl(path):
                if row["method"] != arm:
                    continue
                panel = config["panels"][row["suite"]]
                native = panel["native_review"]
                identity = row["segment"], row["id"]
                if row["recorded_reference"] or identity in observed or monotonic() >= args.deadline - 10:
                    raise ValueError("Transfer needs a complete, distinct fresh panel")
                observed.add(identity)
                groups.add(row["group"])
                scope = result["margin_transfer"].setdefault(row["suite"], {
                    "native_review_sha256": native["sha256"], "baseline": Counter(), "margin_review": Counter()})
                issued = row["status"] == "classified"
                cutoff = (issued and row["model_seconds"] is not None and row["margin"] is not None
                          and not row.get("tool_function_recovery") and original <= row["margin"] < threshold)
                scope["baseline"].update(outcomes(row, row["status"], row["prediction"]))
                scope["margin_review"].update(outcomes(row, "needs_review", None) if cutoff else
                                              outcomes(row, row["status"], row["prediction"]))
                stage = failure_stage(row)
                stages[stage] += 1
                by_suite.setdefault(row["suite"], Counter())[stage] += 1
                if cutoff:
                    output.write(json.dumps({"suite": row["suite"], "id": row["id"], "expected": row["expected"],
                                             "prediction": row["prediction"], "margin": row["margin"],
                                             "validation_status": row["validation_status"]}) + "\n")
                elif spec.get("record_failure_stages"):
                    output.write(json.dumps({"suite": row["suite"], "id": row["id"], "expected": row["expected"],
                                             "prediction": row["prediction"], "stage": stage}) + "\n")
    result.update(status="measured", finished_at=now(), groups=len(groups), source_records=len(observed),
                  proposed_margin=threshold)
    publish("Saved retrospective selective-issuance transfer counts")


if __name__ == "__main__":
    main()
