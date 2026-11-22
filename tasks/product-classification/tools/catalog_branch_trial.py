"""Compare an adapted LFM3 branch router with its unadapted counterpart."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from importlib import import_module
import json
from math import isfinite
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic

from adapter_trials import load_adapter
from archive_trial import reader
from breadth_trial import load_panel
from catalog_branch import BranchChoices
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page


def branch(path):
    return path.partition("/")[0]


def branch_ranking(model, branches, encoded):
    with model.torch.inference_mode():
        output = model.model(**encoded, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        values = output[[tokens[0] for tokens in branches.tokens]].tolist()
    if not all(map(isfinite, values)):
        raise ValueError("The branch model emitted a non-finite option score")
    order = sorted(range(len(values)), key=values.__getitem__, reverse=True)
    return [branches.paths[index] for index in order]


def reserve(original, expanded, predicted_branches, keep=6):
    first = original[:keep]
    source = set(original)
    choices = {scope: [] for scope in predicted_branches if scope is not None}
    for path in expanded:
        if (targets := choices.get(branch(path))) is not None and path not in source and len(targets) < 2:
            targets.append(path)
    # Give each highly ranked branch one place before adding a second from any branch.
    extra = [paths[index] for index in range(2) for paths in choices.values() if len(paths) > index][:2]
    return (first + extra + original[keep:])[:8]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=float)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    history = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=20)
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
              "metrics": {}, "retrieval_metrics": {}, "retrieval_panels": {}, "learned_adapter": spec["adapter"],
              "release_eligible": False, "oracle_branch": "Diagnostic using the expected first-level label"}
    last = 0.0

    def available():
        return monotonic() < args.deadline - 20 and datetime.now(timezone.utc) < wall

    def publish(phase, force=False):
        nonlocal last
        if not force and monotonic() - last < 10:
            return
        last = monotonic()
        scale = 1 if sys.platform == "darwin" else 1024
        result.update(phase=phase, updated_at=now(), peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * scale)
        write_json(folder / f"result-{number:02}.json", result)
        page(report, history, result)

    publish("Loading the sealed LFM3 model and fitted department checkpoint", True)
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    checksum = digest(bundle / "manifest.json")
    if checksum != spec["reference"]["manifest_sha256"]:
        raise ValueError("The branch comparison must use the registered sealed catalog and reader")
    source = next(item for item in history["rounds"] if item["round"] == spec["training_run"])
    config = read_json(TASK / "experiments/configs" / f"{spec['session']}-{spec['training_run']:02}.json")
    if (source.get("adapter") != spec["adapter"] or not source.get("teacher_review")
            or source["reference"] != spec["reference"] or config["training"]["objective"] != "catalog_branch"):
        raise ValueError("The selected weights do not belong to a reviewed catalog branch fit")
    package = "catalog_branch_trial_runtime"
    parse = reader(bundle, package)
    engine = import_module(f"{package}.classifier").Classifier(bundle, args.model_dir)
    engine.warm()
    model = engine.model
    search = import_module(f"{package}.machine_function_search").MachineFunctionSearch(engine.catalog, engine.search)
    choices = BranchChoices(engine.catalog, model.tokenizer)
    model.model = load_adapter(ROOT, model.model, spec["adapter"])
    result.update(device=model.device, branches=len(choices.paths) - 1, standalone_bundle={
        "release_id": manifest["release_id"], "manifest_sha256": checksum, "path": bundle.relative_to(ROOT).as_posix(),
    })
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for name, panel in spec["panels"].items():
            if not available():
                break
            rows, products = load_panel(panel, spec["sample_seed"], parse, engine, manifest, folder)
            actual = [row for row in rows if row["expected"] or row.get("validation_status") != "unresolved"]
            expected_rows = [row for row in actual if row["expected"]]
            counts = result["retrieval_metrics"][name] = {
                method: Counter() for method in ("sealed_lexical", "base_branch", "trained_branch", "oracle_branch")
            }
            receipt = result["retrieval_panels"][name] = {
                "target": len(actual), "paired": 0, "groups": len({row["group"] for row in expected_rows}),
                "families": len({row["expected"].rsplit("/", 1)[0] for row in expected_rows}),
                "evidence_kind": "native provisional" if panel.get("native_review") else "synthetic development",
            }
            for row in actual:
                if not available():
                    break
                product = products[row["id"]]
                expected = row["expected"]
                encoded = model.encode(choices.messages(product))
                with model.model.disable_adapter():
                    unadapted = branch_ranking(model, choices, encoded)
                adapted = branch_ranking(model, choices, encoded)
                ranks = {"base_branch": unadapted, "trained_branch": adapted}
                if not expected:
                    for name_of_arm, order in ranks.items():
                        counts[name_of_arm]["review_controls"] += 1
                        counts[name_of_arm]["appropriate_branch_review"] += order[0] is None
                else:
                    current_branch = branch(expected)
                    entries = search.retrieve_product(product, len(engine.catalog.leaves))
                    expanded = [leaf for leaf, _ in entries]
                    original = [leaf for leaf, _ in search.retrieve_product(product, 8)]
                    deep = [leaf for leaf, _ in search.retrieve_product(product, 48)]
                    alternatives = {
                        method: reserve(original, expanded, order[:3]) if order[0] else original
                        for method, order in ranks.items()
                    }
                    alternatives.update(sealed_lexical=original, oracle_branch=reserve(original, expanded, [current_branch]))
                    for method, shortlist in alternatives.items():
                        values = counts[method]
                        values["eligible"] += 1
                        values["leaf_at_8"] += expected in shortlist
                        values["family_at_8"] += any(
                            expected.rsplit("/", 1)[0] == leaf.rsplit("/", 1)[0] for leaf in shortlist
                        )
                        values["new_leaf_at_8"] += expected in shortlist and expected not in original
                        values["lost_leaf_at_8"] += expected not in shortlist and expected in original
                        values["leaf_beyond_original_48"] += expected in shortlist and expected not in deep
                    for method, order in ranks.items():
                        counts[method]["branch_at_1"] += order[0] == current_branch
                        counts[method]["branch_at_3"] += current_branch in order[:3]
                    counts["sealed_lexical"]["branch_at_1"] += bool(original and branch(original[0]) == current_branch)
                    counts["sealed_lexical"]["branch_at_3"] += current_branch in list(dict.fromkeys(map(branch, original)))[:3]
                output.write(json.dumps({"suite": name, "id": row["id"], "group": row["group"], "expected": expected,
                                         "branches": {key: rank[:5] for key, rank in ranks.items()},
                                         **({"shortlists": alternatives} if expected else {})}) + "\n")
                receipt["paired"] += 1
                output.flush()
                publish(f"Measuring branch predictions and leaf availability · {name} {receipt['paired']}/{len(actual)}")
            publish(f"Saved branch choices for {name}", True)
    complete = len(result["retrieval_panels"]) == len(spec["panels"]) and all(
        panel["target"] == panel["paired"] for panel in result["retrieval_panels"].values()
    )
    result.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved constrained branch predictions and measured distant leaf choices", True)


if __name__ == "__main__":
    main()
