"""Publish independent catalog, fit, model and supplier class-coverage evidence."""

import argparse
from collections import Counter, defaultdict
from html import escape
import json
import os
from pathlib import Path
import sys
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from framework.reporting.html import chart, render, table
from hill_evaluate import verify_checkpoint
from hill_model import assert_inputs
from teacher import FOLDER, RELEASE, TASK, update_current


def source_rows(descriptor):
    path = ROOT / descriptor["path"]
    if digest(path) != descriptor["sha256"]:
        raise ValueError("An archived decision trace has different content")
    with path.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            yield row[descriptor["arm"]] if descriptor.get("arm") else row


def compatible_model_rows(descriptor, catalog):
    previous = descriptor.get("previous_catalog")
    if previous is None:
        yield from source_rows(descriptor)
        return
    path = ROOT / previous["path"]
    if digest(path) != previous["sha256"]:
        raise ValueError("The archived model catalog changed")
    earlier = type(catalog)(path)
    if earlier.languages != catalog.languages:
        raise ValueError("The archived model used different catalog languages")
    for row in source_rows(descriptor):
        paths = set(row["menu"]) | {row["expected"], row["prediction"]}
        for leaf in filter(None, paths):
            parts = leaf.split("/")
            for depth in range(1, len(parts) + 1):
                prefix = "/".join(parts[:depth])
                if prefix not in catalog.nodes or earlier.nodes.get(prefix) != catalog.nodes[prefix]:
                    raise ValueError(f"The archived model used a changed catalog path: {prefix}")
        yield row


def measure(records, descriptor, leaves, *, strict):
    metrics = Counter()
    measurements = defaultdict(Counter)
    controls = {}
    seen = set()
    for row in records:
        identity, expected, path = row["id"], row["expected"], row["prediction"]
        if identity in seen:
            raise ValueError("A comparison trace contains a repeated product identifier")
        seen.add(identity)
        if (path is not None and (path not in leaves or path not in row["menu"])) or (expected and expected not in leaves):
            if strict:
                raise ValueError("A recorded exact or predicted catalog path is outside the verified snapshot")
            metrics["retired_or_unknown"] += 1
            continue
        metrics["records"] += 1
        if not expected:
            controls[identity] = path is None
            metrics["review controls"] += 1
            metrics["correct reviews"] += path is None
            continue
        correct = path == expected
        status = "exact" if correct else "wrong" if path else "review"
        measurements[expected].update({"cases": 1, status: 1, "offered": expected in row["menu"]})
        metrics.update({"eligible": 1, status: 1, "target offered": expected in row["menu"]})
    if len(seen) != descriptor["records"]:
        raise ValueError("The trace is not the complete recorded evaluation slice")
    return metrics, measurements, controls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--report-only", action="store_true", help="Render completed evidence outside an active run")
    started = monotonic()
    args = parser.parse_args()
    config = read_json(args.config)
    assert_inputs(config)
    page_name = config.get("page", "catalog-coverage.html")
    if Path(page_name).name != page_name or Path(page_name).suffix != ".html":
        raise ValueError("The coverage report page must be an HTML filename")
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.classifier import Classifier
    from runtime.ingest import Product

    catalog = Catalog(ROOT / config["current_catalog"])
    all_leaves = set(catalog.leaves)
    contract = read_json(ROOT / config["structured_proof"])
    if (contract["catalog"] != catalog.version or contract["resolved_leaves"] != len(all_leaves)
            or contract["unresolved_leaves"] or contract["validated_conflict_controls"] != len(all_leaves)):
        raise ValueError("The recorded structural verification does not cover the complete current catalog")
    checkpoint = verify_checkpoint(config["adapter"])
    fit_data = read_json(checkpoint / "training.json")
    trained = {row["expected"] for row in fit_data["events"] if row.get("expected") and row.get("answer") != "X"}
    heldout, controls, proof = defaultdict(Counter), {}, {}
    for descriptor in config["model_traces"]:
        stats, scope, reviews = measure(compatible_model_rows(descriptor, catalog), descriptor, all_leaves, strict=True)
        if trained & scope.keys() or heldout.keys() & scope.keys():
            raise ValueError("The confirmed model proof repeats a fitted or previously counted exact leaf")
        proof[descriptor["scope"]] = {**stats, "distinct eligible leaves": len(scope),
                                      "distinct exact leaves": sum(bool(count["exact"]) for count in scope.values())}
        heldout.update(scope)
        for identity, reviewed in reviews.items():
            controls[identity] = reviewed and controls.get(identity, True)
    diagnostic_traces = config.get("diagnostic_model_traces", ())
    diagnostic, diagnostic_proof = {}, {}
    for descriptor in diagnostic_traces:
        stats, scope, reviews = measure(compatible_model_rows(descriptor, catalog), descriptor, all_leaves, strict=True)
        if (reviews or len(scope) != stats["eligible"] or heldout.keys() & scope.keys()
                or diagnostic.keys() & scope.keys()
                or any((leaf in trained) != descriptor["fitted_leaf"] for leaf in scope)):
            raise ValueError("A diagnostic path repeats evidence or differs from the declared fitting exposure")
        diagnostic.update(scope)
        diagnostic_proof[descriptor["scope"]] = {**stats, "fitted_leaf": descriptor["fitted_leaf"]}
    supplier = defaultdict(Counter)
    supplier_proof = {}
    for descriptor in config["supplier_traces"]:
        stats, scope, _ = measure(source_rows(descriptor), descriptor, all_leaves, strict=False)
        supplier_proof[descriptor["scope"]] = {**stats, "distinct eligible leaves": len(scope),
                                              "distinct exact leaves": sum(bool(count["exact"]) for count in scope.values())}
        for leaf, counts in scope.items():
            supplier[leaf].update(counts)
    serializer = Classifier(RELEASE, method="semantic-hybrid")
    serializer.catalog = catalog
    serializer.manifest = {**serializer.manifest, "release_id": config["id"]}
    counts = defaultdict(Counter)

    def rows():
        for leaf in catalog.leaves:
            positive = heldout.get(leaf, {})
            probe = diagnostic.get(leaf, {})
            observed = supplier.get(leaf, {})
            root = leaf.split("/", 1)[0]
            for key in ("all", root):
                totals = counts[key]
                totals.update({"official leaves": 1, "structured conformance leaves": 1, "positive fitted leaves": leaf in trained,
                               "independent model tested leaves": bool(positive), "independent model exact leaves": bool(positive.get("exact")),
                               "supplier reference leaves": bool(observed), "supplier exact leaves": bool(observed.get("exact"))})
                if diagnostic_traces:
                    totals.update({"diagnostic model tested leaves": bool(probe),
                                   "diagnostic model exact leaves": bool(probe.get("exact")),
                                   "distinct model tested leaves": bool(positive or probe),
                                   "distinct model exact leaves": bool(positive.get("exact") or probe.get("exact")),
                                   "leaves model tested or positively fitted": bool(positive or probe or leaf in trained)})
            detail = catalog.result(leaf, "nl-NL")
            if positive.get("exact") or probe.get("exact"):
                product = Product("catalog-evaluation", leaf, leaf, None, "", "und")
                output = serializer.finish(product, "classified", detail=detail)
                if output["Classification"][0]["ClassificationVersion"] != catalog.version:
                    raise ValueError("A measured exact output contains a stale catalog version")
            yield {"path": leaf, "catalog": catalog.version, "hierarchy_nl": catalog.labels(leaf, "nl-NL"),
                   "structured_conformance": True, "positive_training": leaf in trained,
                   "independent_model": dict(positive), "supplier_annotations": dict(observed),
                   **({"diagnostic_model": dict(probe)} if diagnostic_traces else {})}

    coverage = persist(FOLDER / f"{config['id']}-per-leaf.jsonl.gz", rows())
    proof_totals = Counter()
    for cohort in proof.values():
        proof_totals.update(cohort)
    comparisons = {}
    for entry in config.get("comparisons", ()):
        recorded = read_json(ROOT / entry["path"])
        before = recorded["baseline"]
        after = recorded[entry["candidate"]]
        if "all" in before:
            before = before["all"]
            after = after["all"]
        if before["records"] != after["records"] or before["eligible"] != after["eligible"]:
            raise ValueError("A published comparison must have matched eligibility")
        comparisons[entry["scope"]] = {"reference": before, "candidate": after}
    result_path = FOLDER / f"{config['id']}.json"
    report = {"snapshot": catalog.version, "overall": counts["all"], "by_branch": {k: v for k, v in counts.items() if k != "all"},
              "recorded_fit": config["adapter"], "structured_proof": config["structured_proof"],
              "model_proof": proof, "model_records": proof_totals, "supplier_proof": supplier_proof,
              "unique_controls": len(controls), "unique_correct_reviews": sum(controls.values()),
              "per_leaf": coverage, "comparisons": comparisons,
              "invalid_catalog_paths_in_verified_model": 0, "seconds": monotonic() - started}
    if diagnostic_traces:
        report["diagnostic_model_proof"] = diagnostic_proof
    write_json(result_path, report)
    overall = counts["all"]
    page = TASK / "deliverables" / "CurrentState" / page_name
    bundle_path = os.path.relpath(ROOT / coverage["path"], page.parent)
    render(page, "EZ-base catalog coverage", f"Evidence for snapshot {catalog.version}. All figures count distinct level-four paths.",
           [("Coverage by evidence", table(("Evidence", "Level-four categories"), [
                (label, f"{count:,}") for label, count in overall.items()
            ]) + "<p>Supplier figures describe measurements against recorded annotations.</p>"),
            ("Protected model evidence", table(("Scope", "Exact choices", "Wrong", "Eligible", "Appropriate review"), [
                (scope, data.get("exact", 0), data.get("wrong", 0), data.get("eligible", 0),
                 f"{data.get('correct reviews', 0)}/{data.get('review controls', 0)}")
                for scope, data in proof.items()
            ]) + "<p>The protected fixtures use catalog-grounded product evidence and representative supplier file shapes.</p>"),
            *([("Additional model diagnostics", table(("Scope", "Exact choices", "Wrong", "Eligible", "Path positively fitted"), [
                (scope, data.get("exact", 0), data.get("wrong", 0), data["eligible"], "Yes" if data["fitted_leaf"] else "No")
                for scope, data in diagnostic_proof.items()
            ]) + "<p>These observations include paths in fitted product families and are recorded separately from the protected measurements.</p>")]
              if diagnostic_traces else []),
            ("Supplier annotation comparisons", table(("Scope", "Exact choices", "Wrong", "Eligible", "Distinct exact classes"), [
                (scope, data.get("exact", 0), data.get("wrong", 0), data["eligible"], data["distinct exact leaves"])
                for scope, data in supplier_proof.items()
            ])),
            ("Matched scope improvements", table(("Scope", "Eligible", "Reference exact", "Candidate exact",
                                                  "Reference wrong", "Candidate wrong"), [
                (scope, item["candidate"]["eligible"], item["reference"]["correct"], item["candidate"]["correct"],
                 item["reference"]["wrong"], item["candidate"]["wrong"]) for scope, item in comparisons.items()
            ]) + "<p>These matched comparisons document scoped changes. Each class is counted once in the coverage totals.</p>"),
            ("Level-one branches", chart([
                (catalog.nodes[root]["nl-NL"], data["independent model tested leaves"] / data["official leaves"],
                 f"{data['independent model tested leaves']:,}/{data['official leaves']:,}")
                for root, data in sorted(report["by_branch"].items())
            ]) + table(("Branch", "Official leaves", "Positive fit", "Independent model tested", "Model exact", "Supplier exact"), [
                (catalog.nodes[root]["nl-NL"], data["official leaves"], data["positive fitted leaves"],
                 data["independent model tested leaves"], data["independent model exact leaves"], data["supplier exact leaves"])
                for root, data in sorted(report["by_branch"].items())
            ])),
            ("Individual paths", f'<p><a href="{escape(bundle_path, quote=True)}">Download the catalog coverage records</a> '
             f'({coverage["records"]:,} JSON Lines records, gzip).</p>')])
    if not args.report_only:
        update_current(phase=f"Published measured breadth for {len(all_leaves):,} catalog classes",
                       hill_metrics=dict(overall), provenance={"path": result_path.relative_to(ROOT).as_posix(),
                                                              "sha256": digest(result_path)}, device="cpu")


if __name__ == "__main__":
    main()
