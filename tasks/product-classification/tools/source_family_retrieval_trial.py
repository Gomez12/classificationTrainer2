"""Measure catalog-family and lexical role alternatives before semantic scoring."""

import argparse
from collections import Counter, defaultdict
from importlib import import_module
import json
from pathlib import Path
from time import monotonic

from archive_trial import reader
from breadth_trial import load_panel
from catalog_family_retrieval import CatalogFamilyRetrieval
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from role_retrieval import RoleRetrieval


def family(leaf):
    return leaf.rsplit("/", 1)[0]


def candidate_lists(original, families, nominees, roles):
    best = []
    for parent, _ in families:
        best.extend(leaf for leaf, _ in nominees.get(parent, ())[:1])
    role_order = [leaf for leaf, _ in roles]
    known = set(original)
    family_new = [leaf for leaf in best if leaf not in known]
    agreement = [leaf for leaf in role_order[:8] if leaf in family_new]
    role_new = [leaf for leaf in role_order if leaf not in known]
    return {
        "unchanged_eight": original,
        "family_reserve_eight": original[:6] + (family_new + original[6:])[:2],
        "family_expanded_ten": original + family_new[:2],
        "role_expanded_ten": original + role_new[:2],
        "agreement_expanded_ten": original + (agreement + [leaf for leaf in family_new if leaf not in agreement])[:2],
    }


def prior_traces(spec, session, folder):
    run = session["rounds"][spec["paired_run"] - 1]
    config = read_json(TASK / "experiments/configs" / f"{identifier(spec['session'])}-{run['round']:02}.json")
    if (not run.get("teacher_review") or run["status"] != "measured"
            or config["panels"] != spec["panels"] or spec["reference"] != run["reference"]):
        raise ValueError("Expected the same fully measured reviewed source panels and reference")
    saved = run["diagnostics"]
    path = ROOT / saved["path"]
    if not path.resolve().is_relative_to(folder) or digest(path) != saved["sha256"]:
        raise ValueError("Archived baseline outcomes changed")
    result = {}
    for row in read_jsonl(path):
        if row["method"] != "reference":
            continue
        key = row["suite"], row["id"]
        if key in result:
            raise ValueError("Repeated baseline prediction")
        result[key] = row
    if len(result) != sum(panel["count"] for panel in spec["panels"].values()):
        raise ValueError("Incomplete baseline outcomes")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    number = spec["round"]
    archive = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    start = monotonic()
    result = {"round": number, "hypothesis": spec["hypothesis"], "metrics": {},
              "device": "cpu", "status": "running", "release_eligible": False}
    summary = defaultdict(Counter)
    by_source = defaultdict(lambda: defaultdict(Counter))
    groups = set()
    covered = defaultdict(set)

    def publish(phase):
        result.update(phase=phase, updated_at=now(), scale_candidate_measurements=summary,
                      by_source=by_source, evaluated_groups=len(groups),
                      exact_families={name: len(values) for name, values in covered.items()},
                      duration_seconds=round(monotonic() - start, 3))
        write_json(folder / f"result-{number:02}.json", result)
        page(report, archive, result)

    publish("Loading the sealed parser and independent catalog views")
    reference = prior_traces(spec, archive, folder)
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]:
        raise ValueError("Reference release changed")
    package = "source_family_retrieval"
    parse = reader(bundle, package)
    classifier = import_module(f"{package}.classifier").Classifier(bundle, method="lexical-v2")
    classifier.warm()
    family_search = CatalogFamilyRetrieval(classifier.catalog, classifier.search, "catalog_family_reserve")
    role_search = RoleRetrieval(classifier.catalog, classifier.search, "role_chars")
    trace_path = folder / f"diagnostics-{number:02}.jsonl"
    with trace_path.open("x", encoding="utf-8") as trace:
        for suite, panel in spec["panels"].items():
            rows, products = load_panel(panel, spec["sample_seed"], parse, classifier, manifest, folder)
            for row in rows:
                if monotonic() >= args.deadline - 12:
                    result["status"] = "partial"
                    publish("Saved incomplete paired shortlist measurements")
                    return
                previous = reference[suite, row["id"]]
                if (row["expected"], row["group"], row.get("validation_status")) != (
                    previous["expected"], previous["group"], previous["validation_status"]
                ):
                    raise ValueError("The frozen reference or group changed")
                if not (expected := row["expected"]):
                    continue
                prior = previous["candidates"]
                product = products[row["id"]]
                groups.add(row["group"])
                if previous["model_seconds"] is None or len(prior) != 8:
                    ranks = candidate_lists(prior, (), {}, ())
                else:
                    _, families, nominations = family_search.views(product)
                    roles = role_search.rank(product.evidence, product.language)
                    ranks = candidate_lists(prior, families, nominations, roles)
                for name, rank in ranks.items():
                    if len(rank) != len(set(rank)) or any(leaf not in classifier.catalog.nodes for leaf in rank):
                        raise ValueError("Invalid candidate list")
                    for counts in (summary[name], by_source[suite][name]):
                        counts["eligible"] += 1
                        counts["exact_offered"] += expected in rank
                        counts["family_offered"] += any(family(leaf) == family(expected) for leaf in rank)
                        counts["newly_offered"] += expected in rank and expected not in prior
                        counts["previously_offered_lost"] += expected in prior and expected not in rank
                    if expected in rank:
                        covered[name].add(family(expected))
                trace.write(json.dumps({"suite": suite, "id": row["id"], "group": row["group"],
                                        "expected": expected, "ranks": ranks}, ensure_ascii=False) + "\n")
            publish(f"Compared catalog options for {len(groups)} groups")
    result["status"] = "measured"
    publish("Saved paired catalog coverage and recall. Model decisions were unchanged.")


if __name__ == "__main__":
    main()
