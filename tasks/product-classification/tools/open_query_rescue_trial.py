"""Measure classification on new query-discovered options after base review."""

import argparse
from collections import Counter
from importlib import import_module
import json
from pathlib import Path
from statistics import median
from time import monotonic

from archive_trial import reader
from breadth_trial import load_panel
from family_reserve_classification_trial import count, observe
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from open_query_retrieval_trial import paired_inputs


def comparison(spec, archive, folder):
    origin_number = spec["query_round"]
    origin = archive["rounds"][origin_number - 1]
    config = read_json(TASK / "experiments/configs" / f"{identifier(spec['session'])}-{origin_number:02}.json")
    fields = ("query_panels", "sample_seed", "reference", "models")
    if (origin["status"] != "measured" or not origin.get("teacher_review")
            or any(config[key] != spec[key] for key in fields)):
        raise ValueError("Expected the identical reviewed candidate-discovery population")
    descriptor = origin["diagnostics"]
    path = (ROOT / descriptor["path"]).resolve()
    if not path.is_relative_to(folder.resolve()) or digest(path) != descriptor["sha256"]:
        raise ValueError("The candidate discovery trace changed")
    rows = {(row["suite"], row["id"]): row for row in read_jsonl(path)}
    if len(rows) != sum(sum(quotas.values()) for quotas in spec["query_panels"].values()):
        raise ValueError("Expected one query result per article")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=float)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    archive = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
              "metrics": {}, "panels": {}, "panel_scores": {}, "release_eligible": False}
    attempts = Counter()
    stage_durations = []

    def publish(phase):
        result.update(phase=phase, updated_at=now(), retry_attempts=attempts,
                      median_retry_seconds=median(stage_durations) if stage_durations else None)
        write_json(folder / f"result-{number:02}.json", result)
        page(report, archive, result)

    publish("Verifying the sealed query proposals and standalone classification package")
    discovered = comparison(spec, archive, folder)
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]:
        raise ValueError("The reference release changed")
    package = "open_query_review_runtime"
    parse = reader(bundle, package)
    runtime = import_module(f"{package}.classifier")
    classifier = runtime.Classifier(bundle, args.model_dir)
    classifier.warm()
    search = runtime.MachineFunctionSearch(classifier.catalog, classifier.search)
    classifier.series_search = search
    original_lookup = search.retrieve_product
    result["device"] = classifier.model.device
    complete = True
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for suite, panel, seed, cases in paired_inputs(folder, archive, spec):
            rows, products = load_panel(panel, seed, parse, classifier, manifest, folder)
            dataset = {row["id"]: row for row in rows}
            info = {"target": len(cases), "paired": 0, "label": panel["label"],
                    "evidence_kind": "native provisional" if panel.get("native_review") else panel["split"],
                    "groups": len({case["group"] for case in cases}),
                    "families": len({case["expected"].rsplit("/", 1)[0] for case in cases if case["expected"]})}
            result["panels"][suite] = info
            stats = {arm: Counter() for arm in ("reference", "challenger")}
            result["panel_scores"][suite] = stats
            for case in cases:
                if monotonic() >= args.deadline - 18:
                    complete = False
                    break
                identity = case["id"]
                product, row = products[identity], dataset[identity]
                suggestion = discovered[suite, identity]
                if (row["expected"], row["group"], case["candidates"]) != (
                    suggestion["expected"], suggestion["group"], suggestion["original"]
                ):
                    raise ValueError("The archived query was issued for a different source record or ranking")
                before = {"prediction": case["prediction"], "status": case["status"], "candidates": case["candidates"],
                          "seconds": case["latency_seconds"], "model_seconds": case["model_seconds"]}
                after = before
                trial = None
                proposal = suggestion["queries"][spec["query_arm"]]
                substitute = proposal["reserve"]
                added = set(substitute) - set(before["candidates"])
                if case["status"] == "needs_review" and case["model_seconds"] is not None and len(added) > 0:
                    original = original_lookup(product, 8)
                    if [leaf for leaf, _ in original] != before["candidates"] or len(original) != 8 or len(substitute) != 8:
                        raise ValueError("The sealed shortlist has changed")
                    modified = [(leaf, score) for leaf, (_, score) in zip(substitute, original, strict=True)]
                    search.retrieve_product = lambda current, limit: modified if current is product and limit == 8 else original_lookup(current, limit)
                    try:
                        candidate, details = classifier.classify(product)
                    finally:
                        search.retrieve_product = original_lookup
                    trial = observe(candidate, details, classifier.catalog)
                    if (candidate["ProductId"], candidate["Source"]["Locator"]) != (product.product_id, product.location):
                        raise ValueError("The experimental runtime lost article or source identity")
                    attempts["scored"] += 1
                    timing = proposal["query_seconds"] + trial["seconds"]
                    stage_durations.append(timing)
                    accepted = trial["status"] == "classified" and trial["prediction"] in added
                    attempts["accepted"] += accepted
                    after = {**(trial if accepted else before), "seconds": before["seconds"] + timing}
                for arm, decision in (("reference", before), ("challenger", after)):
                    count(stats[arm], row, decision)
                info["paired"] += 1
                output.write(json.dumps({"suite": suite, "id": identity, "group": row["group"],
                                         "expected": row["expected"], "reference": before, "challenger": after,
                                         "trial": trial, "added": sorted(added),
                                         "validation_status": row.get("validation_status")}) + "\n")
                if info["paired"] % 4 == 0:
                    output.flush()
                    publish(f"Compared query-directed review decisions · {suite} · {info['paired']}/{len(cases)}")
            if not complete:
                break
    result.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved schema-validated decisions for the paired query review policy")


if __name__ == "__main__":
    main()
