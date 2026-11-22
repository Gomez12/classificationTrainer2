"""Measure catalog shortlist recall across paired development panels."""

import argparse
from collections import Counter, defaultdict
from copy import copy
from datetime import datetime, timedelta, timezone
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
import sys
from time import monotonic, perf_counter

from archive_trial import reader
from adapter_trials import load_adapter
from breadth_trial import load_panel, recorded_predictions
from build_native_candidate import ROOT, TASK
from build_tabular_candidate import build
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import page
from packed_article_search import PACKED_ARTICLE_MODE, supported_pack
from query_reformulation import QUERY_MODES, QueryReformulation, ReformulatedSearch
from role_retrieval import PROTECTED_COUNTS, RoleRetrieval
from title_retrieval import search_view
from verbatim_evidence_retrieval import VERBATIM_EVIDENCE_MODE, VerbatimEvidenceSearch
from xml_context_search import XMLContextSearch


FUZZY_CONTROLS = {"exact_token_sealed", "unmatched_fuzzy_sealed"}
SEALED_MACHINE = "sealed_machine_function"


def controlled_fuzzy_search(engine, mode):
    lexical = copy(engine.search)
    original_variants = engine.search.variants
    if mode == "exact_token_sealed":
        lexical.variants = lambda token: ()
    else:
        lexical.variants = lambda token: () if token in lexical.index else original_variants(token)
    return search_view(engine.catalog, lexical, "structured_machine_function")


def record_decision_gap(counts, expected, group, original, ranked):
    if (expected, group) != (original["expected"], original["group"]):
        raise ValueError("The earlier outcome refers to a different expected label or group")
    offered = original["candidates"]
    if original["prediction"] == expected:
        stage = "exact"
    elif expected in offered:
        stage = "candidate_offered_but_not_selected"
    elif not offered and ranked[8]:
        stage = "early_review_before_retrieval"
    elif len(offered) == 1 and original["prediction"] == offered[0] and not original.get("model_seconds"):
        stage = "early_single_class_resolution"
    elif offered == [leaf for leaf, _ in ranked[8]]:
        stage = "normal_search_missed_candidate"
    else:
        stage = "different_candidate_list"
    depth = next((size for size, results in ranked.items() if any(leaf == expected for leaf, _ in results)), None)
    counts[stage][str(depth) if depth else "beyond_48"] += 1
    return {"stage": stage, "first_depth_containing_expected": depth,
            "recorded_status": original["status"], "recorded_prediction": original["prediction"],
            "recorded_candidates": offered}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    number = spec["round"]
    session = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall_deadline = datetime.fromisoformat(spec["wall_deadline"])
    current = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
               "metrics": {}, "device": "cpu", "retrieval_metrics": {}, "retrieval_panels": {}}
    last_update = 0.0

    def available():
        return (monotonic() < args.deadline - 15
                and datetime.now(timezone.utc) < wall_deadline - timedelta(seconds=15))

    def checkpoint(phase, force=False):
        nonlocal last_update
        if not force and monotonic() - last_update < 8:
            return
        last_update = monotonic()
        current.update(phase=phase, updated_at=now(),
                       peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{number:02}.json", current)
        page(report, session, current)

    checkpoint("Building indexes from the verified catalog", True)
    bundle = (ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
              if spec.get("bundle") else build())
    manifest = verify(bundle)
    manifest_sha256 = digest(bundle / "manifest.json")
    if (expected := spec.get("reference", {}).get("manifest_sha256")) and expected != manifest_sha256:
        raise ValueError("The sealed retrieval reference changed")
    current["standalone_bundle"] = {"release_id": manifest["release_id"], "path": bundle.relative_to(ROOT).as_posix(),
                                    "manifest_sha256": manifest_sha256}
    parse = reader(bundle, "retrieval_trial_runtime")
    modes = spec["retrieval_modes"]
    depths = tuple(spec.get("rank_depths", (8, 12, 24)))
    if not depths or 8 not in depths or tuple(sorted(set(depths))) != depths or depths[0] < 1 or depths[-1] > 48:
        raise ValueError("Expected distinct ascending ranking depths including eight")
    query_modes = {name: ("adapted", name.removeprefix("adapted_"))
                   if name.startswith("adapted_") else ("base", name)
                   for name in modes if name.removeprefix("adapted_") in QUERY_MODES}
    use_query = bool(query_modes)
    use_model = use_query or VERBATIM_EVIDENCE_MODE in modes
    factory = import_module("retrieval_trial_runtime.classifier").Classifier
    engine = factory(bundle, args.model_dir, method="semantic-fusion") if use_model else factory(bundle, method="lexical-v2")
    engine.warm()
    reformulations = {}
    if use_model:
        current["device"] = engine.model.device
    if use_query:
        if adapter := spec.get("query_adapter"):
            engine.model.model = load_adapter(ROOT, engine.model.model, adapter)
            reformulations["base"] = QueryReformulation(engine.model, engine.search,
                                                      engine.model.model.disable_adapter)
            reformulations["adapted"] = QueryReformulation(engine.model, engine.search)
            current["learned_query_adapter"] = adapter
        else:
            reformulations["base"] = QueryReformulation(engine.model, engine.search)
    role_search = (RoleRetrieval(engine.catalog, engine.search, "role_chars")
                   if PROTECTED_COUNTS.keys() & set(modes) else None)
    methods = {}
    for mode in modes:
        if mode in query_modes:
            variant, query = query_modes[mode]
            methods[mode] = ReformulatedSearch(reformulations[variant], query)
        elif mode == VERBATIM_EVIDENCE_MODE:
            methods[mode] = VerbatimEvidenceSearch(engine.catalog, engine.search, engine.model)
        elif mode in FUZZY_CONTROLS:
            methods[mode] = controlled_fuzzy_search(engine, mode)
        elif mode == SEALED_MACHINE:
            search_type = import_module("retrieval_trial_runtime.machine_function_search").MachineFunctionSearch
            methods[mode] = search_type(engine.catalog, engine.search)
        else:
            methods[mode] = search_view(engine.catalog, engine.search, mode, role_search)
    recorded = {}
    if "recorded_reference" in spec:
        if use_model or depths != (8, 12, 24, 48) or "xml_rank_article_fields" not in methods:
            raise ValueError("Decision-gap replay requires the unchanged four-depth CPU retrieval baseline")
        recorded = recorded_predictions(spec, manifest_sha256, spec["recorded_reference"]["device"])
        if set(recorded) != set(spec["panels"]):
            raise ValueError("Every decision-gap panel must align with the archived outcome")
        current["decision_gaps"] = {}
    complete = True
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for name, cfg in spec["panels"].items():
            rows, products = load_panel(cfg, spec["sample_seed"], parse, engine, manifest, folder)
            if len(rows) != cfg["count"]:
                raise ValueError("The evaluation panel is smaller than predeclared")
            eligible = [row for row in rows if row["expected"]]
            if not eligible:
                raise ValueError("Retrieval requires at least one eligible outcome")
            panel = {"target": len(eligible), "paired": 0, "groups": len({row["group"] for row in eligible}),
                     "families": len({row["expected"].rsplit("/", 1)[0] for row in eligible}),
                     "branches": len({row["expected"].split("/")[0] for row in eligible}),
                     "evidence_kind": "native provisional" if cfg.get("native_review") else "synthetic development",
                     "sha256": cfg.get("native_review", cfg)["sha256"]}
            current["retrieval_panels"][name] = panel
            gaps = defaultdict(Counter)
            if recorded:
                current["decision_gaps"][name] = gaps
            counters = {mode: Counter() for mode in modes}
            times = {mode: [] for mode in modes}
            generation_times = {name: [] for name in reformulations}
            for row in eligible:
                if not available():
                    complete = False
                    break
                product = products[row["id"]]
                expected = row["expected"]
                family = expected.rsplit("/", 1)[0]
                for mode, method in methods.items():
                    started = perf_counter()
                    if isinstance(method, XMLContextSearch) or mode == SEALED_MACHINE:
                        lists = {limit: method.retrieve_product(product, limit) for limit in depths}
                    else:
                        lists = {limit: method.retrieve(product.evidence, limit, product.language) for limit in depths}
                    candidates = [leaf for leaf, _ in lists[8]]
                    times[mode].append(perf_counter() - started)
                    counts = counters[mode]
                    counts["eligible"] += 1
                    if mode == PACKED_ARTICLE_MODE:
                        counts["corroborated_packs"] += supported_pack(product.evidence)
                    for limit, ranked in lists.items():
                        counts[f"leaf_at_{limit}"] += any(leaf == expected for leaf, _ in ranked)
                        if mode == SEALED_MACHINE:
                            counts[f"family_at_{limit}"] += any(
                                leaf.rsplit("/", 1)[0] == family for leaf, _ in ranked
                            )
                    if mode != SEALED_MACHINE:
                        counts["family_at_8"] += any(leaf.rsplit("/", 1)[0] == family for leaf in candidates[:8])
                    query = (reformulations[query_modes[mode][0]].query(product.evidence)[0]
                             if mode in query_modes else None)
                    gap = (record_decision_gap(gaps, expected, row["group"], recorded[name][row["id"]], lists)
                           if recorded and mode == "xml_rank_article_fields" else None)
                    output.write(json.dumps({"suite": name, "method": mode, "id": row["id"],
                                             "expected": expected, "candidates": candidates,
                                             "query": query,
                                             **({"verbatim_selection": method.last} if mode == VERBATIM_EVIDENCE_MODE else {}),
                                             **({"decision_gap": gap} if gap else {}),
                                             **({"exact_in_depths": [limit for limit, ranked in lists.items()
                                                  if any(leaf == expected for leaf, _ in ranked)]}
                                                if mode == SEALED_MACHINE else {}),
                                             "candidate_counts": {limit: len(ranked) for limit, ranked in lists.items()}}) + "\n")
                for variant, generator in reformulations.items():
                    query, seconds = generator.query(product.evidence)
                    generation_times[variant].append(seconds)
                    item = panel.setdefault("query_generation", {}).setdefault(variant, Counter())
                    item["positive_queries"] += 1
                    item["usable_positive_queries"] += bool(query)
                panel["paired"] += 1
                checkpoint(f"Measuring shortlist recall · {name} {panel['paired']}/{panel['target']}")
            current["retrieval_metrics"][name] = {
                mode: {**counts, "median_seconds": median(times[mode]) if times[mode] else None}
                for mode, counts in counters.items()
            }
            for variant, values in generation_times.items():
                if values:
                    panel["query_generation"][variant]["positive_median_seconds"] = median(values)
            if complete and spec.get("measure_query_review"):
                for row in rows:
                    if row["expected"] or row.get("validation_status") == "unresolved":
                        continue
                    if not available():
                        complete = False
                        break
                    for variant, generator in reformulations.items():
                        query, seconds = generator.query(products[row["id"]].evidence)
                        entry = panel["query_generation"][variant]
                        entry["insufficient_queries"] += 1
                        entry["usable_insufficient_queries"] += bool(query)
                        output.write(json.dumps({"suite": name, "method": variant + "_review", "id": row["id"],
                                                 "expected": None, "query": query, "query_seconds": seconds}) + "\n")
            output.flush()
            checkpoint(f"Saved shortlist results for {name}", True)
            if not complete:
                break
    current.update(status="measured" if complete else "partial", finished_at=now())
    checkpoint("Saved paired shortlist recall and time measurements", True)


if __name__ == "__main__":
    main()
