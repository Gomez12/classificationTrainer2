"""Estimate how many absent native labels can be found using wider catalog retrieval."""

import argparse
from collections import Counter, defaultdict
from importlib import import_module
import json
from pathlib import Path
from statistics import median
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
from source_failure_partition_trial import checked_traces, family


WIDTHS = (8, 12, 24, 48, 72)


def append_distinct(original, views):
    selected = list(original)
    for ranked in views:
        leaf = next((path for path in ranked if path not in selected), None)
        if leaf:
            selected.append(leaf)
    return selected


def summarize(counters, paths, expected, previous):
    correct_family = family(expected)
    counters["eligible"] += 1
    for width in WIDTHS:
        offered = paths[:width]
        counters[f"leaf_at_{width}"] += expected in offered
        counters[f"family_at_{width}"] += any(family(path) == correct_family for path in offered)
        counters[f"new_leaf_at_{width}"] += expected in offered and expected not in previous
        counters[f"lost_leaf_at_{width}"] += expected in previous and expected not in offered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    archive = read_json(folder / "progress.json")
    dashboard = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    counters = defaultdict(Counter)
    cohorts = defaultdict(lambda: defaultdict(Counter))
    families, groups = set(), set()
    latencies = []
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "metrics": {},
              "device": "cpu", "release_eligible": False}

    def publish(phase):
        result.update(phase=phase, updated_at=now(), exact_families=len(families),
                      eligible_groups=len(groups), retrieval_ceiling=counters,
                      by_cohort=cohorts,
                      median_retrieval_seconds=median(latencies) if latencies else None)
        write_json(folder / f"result-{number:02}.json", result)
        page(dashboard, archive, result)

    publish("Loading the verified catalog and prior matched predictions")
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    sealed = verify(bundle)
    if digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]:
        raise ValueError("Unexpected reference manifest")
    prefix = "source_retrieval_ceiling"
    parse = reader(bundle, prefix)
    runtime = import_module(f"{prefix}.classifier")
    engine = runtime.Classifier(bundle, method="lexical-v2")
    engine.warm()
    lexical = runtime.MachineFunctionSearch(engine.catalog, engine.search)
    role_index = RoleRetrieval(engine.catalog, engine.search, "role_chars")
    family_index = CatalogFamilyRetrieval(engine.catalog, engine.search, "catalog_family_reserve")
    last = monotonic()
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for descriptor in spec["previous_development"]:
            if descriptor["session"] == spec["session"]:
                prior = archive["rounds"][descriptor["round"] - 1]
                source = (ROOT / prior["diagnostics"]["path"]).resolve()
                if (prior["round"] >= number or prior["status"] != "measured" or not prior.get("teacher_review")
                        or not source.is_relative_to(folder)
                        or digest(source) != descriptor["trace_sha256"]
                        or prior["diagnostics"]["sha256"] != descriptor["trace_sha256"]):
                    raise ValueError("Current-session prediction reuse requires a reviewed and pinned trace")
                traced = read_jsonl(source)
            else:
                traced = checked_traces(descriptor)
            previous = {(row["suite"], row["id"]): row for row in traced if row["method"] == "reference"}
            receipt = TASK / "experiments/configs" / f"{identifier(descriptor['session'])}-{descriptor['round']:02}.json"
            if len(previous) != descriptor["articles"] or digest(receipt) != descriptor["config_sha256"]:
                raise ValueError("Archived outcomes differ from the sealed panel configuration")
            config = read_json(receipt)
            for name, panel in config["panels"].items():
                cohort = "dirtyinput" if "native_review" in panel else "golden_synthetic"
                rows, products = load_panel(panel, config["sample_seed"], parse, engine, sealed, folder)
                for row in rows:
                    if monotonic() >= args.deadline - 15:
                        result["status"] = "partial"
                        publish("Saved fully matched retrieval cases before the checkpoint")
                        return
                    if not (expected := row["expected"]):
                        continue
                    saved = previous[name, row["id"]]
                    if (expected, row["group"]) != (saved["expected"], saved["group"]):
                        raise ValueError("Archived reference no longer matches the sealed product")
                    product = products[row["id"]]
                    before = monotonic()
                    wide = [p for p, _ in lexical.retrieve_product(product, max(WIDTHS))]
                    role = [p for p, _ in role_index.rank(product.evidence, product.language)]
                    _, nominated_families, nominations = family_index.views(product)
                    nominees = [p for parent, _ in nominated_families for p, _ in nominations.get(parent, ())]
                    original = saved["candidates"]
                    mixed = list(dict.fromkeys(original[:6] + nominees[:3] + role[:6] + wide + role))
                    latencies.append(monotonic() - before)
                    groups.add(row["group"])
                    families.add(family(expected))
                    arms = {"sealed_shortlist": original, "wide_current": wide, "role_chars": role,
                            "reserved_family_and_role": mixed, "any_wide_view": list(dict.fromkeys(wide + role + nominees))}
                    if spec.get("measure_preserved_expansion"):
                        views = {"wide": wide, "family": nominees, "role": role}
                        for method, sources in spec["measure_preserved_expansion"].items():
                            if len(sources) != 4:
                                raise ValueError("Allow exactly four additional candidate views")
                            arms[method] = (append_distinct(original, [views[source] for source in sources])
                                            if len(original) == 8 else original)
                    for arm, paths in arms.items():
                        summarize(counters[arm], paths, expected, original)
                        summarize(cohorts[cohort][arm], paths, expected, original)
                    for results in (counters, cohorts[cohort]):
                        results["any_wide_view"]["leaf_in_any"] += expected in arms["any_wide_view"]
                        results["any_wide_view"]["family_in_any"] += any(
                            family(candidate) == family(expected) for candidate in arms["any_wide_view"])
                    output.write(json.dumps({"suite": name, "group": row["group"], "expected": expected,
                        "positions": {arm: paths.index(expected) + 1 if expected in paths else None
                                      for arm, paths in arms.items()},
                        "family_positions": {arm: next((i for i, p in enumerate(paths, 1)
                                                        if family(p) == family(expected)), None)
                                             for arm, paths in arms.items()}}) + "\n")
                    if monotonic() - last > 15:
                        last = monotonic()
                        output.flush()
                        publish(f"Compared all view depths for {len(groups)} groups")
    result["status"] = "measured"
    publish("Saved widened catalog recall and current-shortlist controls")


if __name__ == "__main__":
    main()
