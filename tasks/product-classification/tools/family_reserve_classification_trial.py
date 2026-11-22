"""Measure end-to-end effects of a fixed-width catalog-family shortlist."""

import argparse
from collections import Counter
from importlib import import_module
import json
from pathlib import Path
from statistics import median
from time import monotonic

from archive_trial import reader
from breadth_trial import load_panel, validate_native_panels
from catalog_family_retrieval import CatalogFamilyRetrieval
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from title_trial import predicted


def reserve(original, families, nominees):
    if len(original) != 8:
        return original
    occupied = {leaf for leaf, _ in original}
    replacements = []
    for family, _ in families:
        candidates = nominees.get(family, ())
        if candidates and (leaf := candidates[0][0]) not in occupied:
            replacements.append(leaf)
            occupied.add(leaf)
        if len(replacements) == 2:
            break
    tail = [(leaf, original[6 + index][1]) for index, leaf in enumerate(replacements)]
    return original[:6] + (tail + original[6:])[:2]


def observe(result, info, catalog):
    status, leaf = predicted(result)
    if leaf and leaf not in catalog.nodes:
        raise ValueError("Classification used an unknown catalog leaf")
    if (result["ProductId"] is None or not result["Source"]["Locator"] or status == "error"):
        raise ValueError("Inference failed or source traceability was lost")
    return {"prediction": leaf, "status": status, "candidates": info["candidates"],
            "seconds": info["seconds"], "model_seconds": info["model_seconds"]}


def count(stats, row, result):
    expected = row["expected"]
    outcome = result["prediction"]
    stats["cases"] += 1
    stats["classified"] += bool(outcome)
    if expected:
        stats["eligible"] += 1
        stats["eligible_classified"] += bool(outcome)
        stats["correct"] += outcome == expected
        stats["wrong"] += bool(outcome and outcome != expected)
        stats["shortlist_hits"] += expected in result["candidates"]
    elif row.get("validation_status") == "unresolved":
        stats["unresolved"] += 1
    else:
        stats["ambiguous"] += 1
        stats["appropriate_abstentions"] += result["status"] == "needs_review"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, round_number = args.spec.parent, spec["round"]
    session = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    result = {"round": round_number, "hypothesis": spec["hypothesis"], "status": "running",
              "started_at": now(), "metrics": {}, "panels": {}, "panel_scores": {}, "release_eligible": False}

    def publish(phase):
        result.update(phase=phase, updated_at=now())
        write_json(folder / f"result-{round_number:02}.json", result)
        page(report, session, result)

    publish("Verifying the pinned parser, model and catalog evidence")
    validate_native_panels(spec["panels"])
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]:
        raise ValueError("The reference release changed")
    package = "family_reserve_runtime"
    parse = reader(bundle, package)
    sealed = import_module(f"{package}.classifier")
    classifier = sealed.Classifier(bundle, args.model_dir)
    classifier.warm()
    original_search = sealed.MachineFunctionSearch(classifier.catalog, classifier.search)
    challenger = sealed.MachineFunctionSearch(classifier.catalog, classifier.search)
    family_search = CatalogFamilyRetrieval(classifier.catalog, classifier.search, "catalog_family_reserve")
    result["device"] = classifier.model.device
    times = {"reference": [], "challenger": []}
    complete = True
    with (folder / f"diagnostics-{round_number:02}.jsonl").open("x", encoding="utf-8") as output:
        for name, descriptor in spec["panels"].items():
            rows, products = load_panel(descriptor, spec["sample_seed"], parse, classifier, manifest, folder)
            summary = {"label": descriptor["label"], "target": len(rows), "paired": 0,
                       "dataset_sha256": (descriptor.get("native_review") or descriptor)["sha256"],
                       "evidence_kind": "native provisional" if descriptor.get("native_review") else descriptor["split"],
                       "groups": len({row["group"] for row in rows}),
                       "families": len({row["expected"].rsplit("/", 1)[0] for row in rows if row["expected"]}),
                       "changed_shortlists": 0, "classifier_calls_saved": 0}
            result["panels"][name] = summary
            stats = {method: Counter() for method in ("reference", "challenger")}
            result["panel_scores"][name] = stats
            for row in rows:
                if monotonic() >= args.deadline - 20:
                    complete = False
                    break
                product = products[row["id"]]
                classifier.series_search = original_search
                baseline, info = classifier.classify(product)
                before = observe(baseline, info, classifier.catalog)
                if baseline["ProductId"] != product.product_id or baseline["Source"]["Locator"] != product.location:
                    raise ValueError("Original product identity or locator was lost")
                after = before
                ranked = original_search.retrieve_product(product, 8) if info["model_seconds"] is not None else []
                if len(ranked) == 8:
                    if [leaf for leaf, _ in ranked] != info["candidates"]:
                        raise ValueError("The reference candidate order changed")
                    started = monotonic()
                    _, families, nominees = family_search.views(product)
                    trial = reserve(ranked, families, nominees)
                    retrieval_seconds = monotonic() - started
                    if trial != ranked:
                        summary["changed_shortlists"] += 1
                        saved = challenger.retrieve_product
                        challenger.retrieve_product = lambda current, limit: trial if current is product and limit == 8 else saved(current, limit)
                        classifier.series_search = challenger
                        try:
                            classified, telemetry = classifier.classify(product)
                            after = observe(classified, telemetry, classifier.catalog)
                            if classified["ProductId"] != product.product_id or classified["Source"]["Locator"] != product.location:
                                raise ValueError("Experimental product identity or locator was lost")
                        finally:
                            challenger.retrieve_product = saved
                    after = {**after, "seconds": after["seconds"] + retrieval_seconds}
                summary["paired"] += 1
                summary["classifier_calls_saved"] += not (after["candidates"] != before["candidates"])
                for method, decision in (("reference", before), ("challenger", after)):
                    count(stats[method], row, decision)
                    times[method].append(decision["seconds"])
                output.write(json.dumps({"suite": name, "id": row["id"], "group": row["group"],
                                         "expected": row["expected"], "reference": before, "challenger": after,
                                         "validation_status": row.get("validation_status")}) + "\n")
                if summary["paired"] % 8 == 0:
                    output.flush()
                    publish(f"Comparing {name} · {summary['paired']}/{len(rows)} articles")
            if not complete:
                break
    result.update(status="measured" if complete else "partial", finished_at=now(),
                  metrics={method: {"median_latency_seconds": median(values) if values else None}
                           for method, values in times.items()})
    publish("Saved the matched end-to-end family reserve outcomes")


if __name__ == "__main__":
    main()
