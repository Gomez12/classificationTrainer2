"""Locate candidate-discovery and semantic-choice errors without changing their decisions."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic

from archive_trial import reader
from breadth_trial import load_panel
from catalog_full_label import FullLabelSupport
from compatibility_package_scope_trial import checked_receipt, original_reference_receipt, recorded_cases
from declared_interface_guard import DeclaredInterfaceGuard
from explicit_variant_search import ExplicitVariant
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from mortise_lock_search import MortiseLockEvidence
from role_retrieval import product_fields, words


def threshold_depth(expected, ranked):
    for index, (path, _) in enumerate(ranked, 1):
        if path == expected:
            for depth in (8, 24, 48):
                if index <= depth:
                    return f"at_{depth}"
    return "beyond_48"


def label_support(catalog, expected, product):
    title, description, traits = map(lambda field: set(words(field)), product_fields(product.evidence))
    parent = catalog.nodes[expected.rsplit("/", 1)[0]]
    whole, title_overlap, other_overlap, distinctive_overlap = False, False, False, False
    for language, label in catalog.nodes[expected].items():
        terms = set(words(label))
        if not terms:
            continue
        whole |= terms <= title | description | traits
        title_overlap |= bool(terms & title)
        other_overlap |= bool(terms & (description | traits))
        distinctive = terms - set(words(parent.get(language, "")))
        distinctive_overlap |= bool(distinctive & (title | description | traits))
    return {"whole_label": whole, "title_term": title_overlap, "other_term": other_overlap,
            "distinctive_term": distinctive_overlap}


def stage(past, expected):
    if past["prediction"] == expected:
        return "exact"
    if not past["model_seconds"]:
        return "before_semantic_choice"
    if expected in past["candidates"]:
        return "offered_but_not_selected"
    if any(path.rsplit("/", 1)[0] == expected.rsplit("/", 1)[0] for path in past["candidates"]):
        return "sibling_only"
    return "missing_family"


def audit_interface_boundaries(engine, panel, manifest, settings, parse, folder, output):
    rows, products = load_panel(panel, settings["sample_seed"], parse, engine, manifest, folder)
    policies = settings["directed_options"]
    if set(policies) != {row["id"] for row in rows}:
        raise ValueError("The directed test must cover each registered boundary fixture")
    guard = DeclaredInterfaceGuard(engine.catalog)
    evidence = Counter()
    for row in rows:
        options = policies[row["id"]]
        prior, *alternatives = options["paths"]
        expected = options["corrected_leaf"]
        if (not set(options["paths"]) <= set(engine.catalog.leaves)
                or (expected and expected != row["expected"])):
            raise ValueError("Directed test options or correction differ from the official confirmation record")
        product = products[row["id"]]
        explicit, conflicts, found = guard.compare(product.evidence, prior, [prior, *alternatives])
        evidence.update(("cases", "correct" if found == expected else "failure"))
        evidence["required_changes"] += expected is not None
        evidence["protected_boundaries"] += expected is None
        output.write(json.dumps({"suite": "interface_directed", "id": row["id"], "artificial_incumbent": prior,
                                 "corrected": found, "expected_correction": expected, "explicit": explicit,
                                 "conflicts": conflicts}) + "\n")
    return evidence, guard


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
    deadline = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=10)
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running",
              "started_at": now(), "device": "cpu", "metrics": {}, "native_panels": {}, "stage_totals": {},
              "method": "Replay prior matched decisions and inspect current catalog vocabulary. No learned inference."}

    def publish(phase):
        result.update(phase=phase, updated_at=now(),
                      peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss
                      * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{number:02}.json", result)
        page(report, archive, result)

    publish("Checking sealed article provenance and earlier decisions")
    receipt = checked_receipt(spec["matched_receipt"])
    observed = recorded_cases(original_reference_receipt(spec, receipt))
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    fingerprint = digest(bundle / "manifest.json")
    if fingerprint != receipt["challenger"]["manifest_sha256"] or fingerprint != spec["reference"]["manifest_sha256"]:
        raise ValueError("The evaluation requires the pinned recommendation")
    module = "evidence_gap_runtime"
    read_file = reader(bundle, module)
    factory = import_module(f"{module}.classifier").Classifier
    classifier = factory(bundle, method="lexical-v2")
    classifier.warm()
    catalog, lexical = classifier.catalog, classifier.search
    package = import_module(f"{module}.machine_function_search")
    deployed_search = package.MachineFunctionSearch(catalog, lexical)
    full_label = FullLabelSupport(catalog) if spec.get("probe_full_label") else None
    visited = set()
    totals = Counter()
    result["standalone_bundle"] = receipt["challenger"]
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        explicit_variant = None
        if fixture := spec.get("probe_explicit_variant"):
            explicit_variant = ExplicitVariant(catalog)
            rows, products = load_panel(fixture, spec["sample_seed"], read_file, classifier, manifest, folder)
            scope = result["explicit_variant_fixture_scope"] = Counter()
            for row in rows:
                scope["records"] += 1
                if path := explicit_variant.choose(products[row["id"]]):
                    scope["nominated"] += 1
                    scope["supported"] += row["expected"] == path
                    scope["unsupported"] += row["expected"] != path
                    output.write(json.dumps({"suite": "explicit_variant_fixture", "id": row["id"],
                                             "expected": row["expected"], "nominated": path}) + "\n")
        interface = None
        if settings := spec.get("probe_interface"):
            result["interface_directed"], interface = audit_interface_boundaries(
                classifier, settings["panel"], manifest, {**settings, "sample_seed": spec["sample_seed"]},
                read_file, folder, output)
        mortise = MortiseLockEvidence(catalog, require_rating=True) if spec.get("probe_rated_lock") else None
        if mortise:
            fixture = spec["probe_rated_lock"]
            rows, products = load_panel(fixture, spec["sample_seed"], read_file, classifier, manifest, folder)
            scope = Counter()
            result["rated_mortise_fixture_scope"] = scope
            for row in rows:
                path = mortise.choose(products[row["id"]])
                scope["records"] += 1
                if path:
                    scope["nominated"] += 1
                    scope["supported"] += row["expected"] == path
                    scope["unsupported"] += row["expected"] != path
                    output.write(json.dumps({"suite": "rated_mortise_fixture", "id": row["id"],
                                             "expected": row["expected"], "nominated": path}) + "\n")
        for name, panel in spec["panels"].items():
            if monotonic() >= args.deadline - 10 or datetime.now(timezone.utc) >= deadline:
                break
            if panel["native_review"]["sha256"] != receipt["panels"][name]["native_review_sha256"]:
                raise ValueError("The fixed native article expectation changed")
            rows, products = load_panel(panel, spec["sample_seed"], read_file, classifier, manifest, folder)
            counters = Counter()
            for row in rows:
                key = name, row["id"]
                old = observed[key]
                product = products[row["id"]]
                if key in visited or (row["group"], row["expected"], row["validation_status"], product.language) != (
                        old["group"], old["expected"], old["validation_status"], old["evaluated_input_language"]):
                    raise ValueError("The parsed article no longer matches prior measurements")
                visited.add(key)
                counters["articles"] += 1
                expected = row["expected"]
                if explicit_variant and (path := explicit_variant.choose(product)):
                    counters["explicit_variant_nominations"] += 1
                    offered = old["candidates"]
                    admissible = (old["status"] == "needs_review" and old["model_seconds"] is not None
                                  and len(offered) == 8 and path not in offered[1:])
                    counters["explicit_variant_applies"] += admissible
                    counters["explicit_variant_matching"] += path == expected
                    output.write(json.dumps({"suite": name, "id": row["id"], "stage": "explicit_variant_scope",
                                             "expected": expected, "nominated": path, "prior_status": old["status"],
                                             "eligible_review_path": admissible, "prior_shortlist": offered}) + "\n")
                if mortise and (path := mortise.choose(product)):
                    counters["rated_mortise_admissible"] += 1
                    if (old["model_seconds"] is not None and len(old["candidates"]) == 8
                            and not deployed_search.query(product) and not deployed_search.supported_leaf(product)
                            and path not in old["candidates"]):
                        counters["rated_mortise_possible_order_change"] += 1
                        counters["rated_mortise_matching"] += expected == path
                        output.write(json.dumps({"suite": name, "id": row["id"], "stage": "rated_mortise_scope",
                                                 "expected": expected, "nominated": path,
                                                 "prior_status": old["status"]}) + "\n")
                if interface and old["status"] == "classified" and old["model_seconds"] is not None:
                    _, _, correction = interface.compare(product.evidence, old["prediction"], old["candidates"])
                    counters["interface_prior_issues_examined"] += 1
                    counters["interface_interventions"] += correction is not None
                    if correction:
                        output.write(json.dumps({"suite": name, "id": row["id"], "stage": "interface_scope",
                                                 "expected": expected, "reference": old["prediction"],
                                                 "correction": correction}) + "\n")
                if full_label and (candidate := full_label.choose(product.evidence)):
                    offered = old["candidates"]
                    proposed = offered if candidate in offered or len(offered) != 8 else [*offered[:-1], candidate]
                    control = row["validation_status"]
                    success = ("exact" if expected == candidate else "wrong") if expected else control
                    counters.update(("official_label_candidates", f"official_label_{success}"))
                    if offered != proposed:
                        counters.update(("official_label_changed_lists", f"official_label_changed_{success}"))
                        counters["official_label_displaced_exact"] += expected in offered and expected not in proposed
                    output.write(json.dumps({"suite": name, "id": row["id"], "expected": expected,
                                             "stage": "official_label_probe", "outcome": success,
                                             "candidate": candidate, "registered_status": control,
                                             "changes_offered": offered != proposed, "prior_status": old["status"]}) + "\n")
                if not expected:
                    counters[row["validation_status"]] += 1
                    continue
                where = stage(old, expected)
                support = label_support(catalog, expected, product)
                depth = threshold_depth(expected, deployed_search.retrieve_product(product, 48))
                weight = f"{where}:{depth}"
                counters.update({"eligible": 1, where: 1, weight: 1})
                counters.update(f"{where}:{key}" for key, value in support.items() if value)
                output.write(json.dumps({"suite": name, "id": row["id"], "stage": where, "raw_depth": depth,
                                         "expected": expected, "prior_status": old["status"],
                                         "prior_prediction": old["prediction"], **support}) + "\n")
            totals.update(counters)
            result["native_panels"][name] = counters
            result["stage_totals"] = totals
            output.flush()
            publish(f"Localized discovery and decision gaps for {totals['articles']} native records")
    result.update(status="measured" if visited == observed.keys() else "partial", finished_at=now())
    publish("Saved verified fixed-cohort error stages and official label evidence")


if __name__ == "__main__":
    main()
