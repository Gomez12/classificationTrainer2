"""Measure native catalog class and feature transfer on fixed product groups."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from functools import partial
from time import monotonic

from deliverables.WebTest.server import Engine
from runtime.class_roles import catalog_native_role
from runtime.dense import DenseSearch
from runtime.infer import extract_features
from tools.embedding_confirmation import FixedSearch, exact_strata, loaded_indexes
from tools.embedding_session import lexical_channels, rank_candidates, retrieve
from tools.ordered_evaluate import measure
from tools.ordered_native_curriculum import read_rules
from tools.prepare_cases import ARTIFACTS
from tools.retrieval_session import checked_rows, checksum, read_json, save_json
from tools.gpu_capacity import wait_for_gpu


def real_product(row):
    return {"product_id": row.get("product_id") or row["id"], "supplier_id": row.get("supplier_id"),
            "source": row["source"], "ordinal": row.get("ordinal"),
            "group_id": row["group_id"],
            "evidence": {row["locale"]: row["evidence"]}}


def language_pairs(cases, outcomes):
    pairs = defaultdict(list)
    for row, out in zip(cases, outcomes, strict=True):
        pairs[(row["group_id"], row["version"])].append((row, out))
    counts = Counter(pairs=0, both_exact=0, same_decision=0, one_exact=0)
    for group in pairs.values():
        if len(group) != 2 or {row["locale"] for row, _ in group} != {"fr", "nl"}:
            continue
        predicted = [out["class_id"] for _, out in group]
        exact = sum(out["class_id"] == row["class_id"] for row, out in group)
        counts.update(pairs=1, both_exact=exact == 2, one_exact=exact == 1,
                      same_decision=predicted[0] == predicted[1])
    return counts


def branch(engine, cases, wide, policy, rules):
    reference = deepcopy(engine.policy)
    try:
        engine.policy["search"] = "original"
        if adapter := policy.get("adapter"):
            if policy.get("insulation_only"):
                engine.policy["epbd_verifier"] = adapter["name"]
            else:
                engine.policy["class_verifier"].update(name=adapter["name"])
        if "weight" in policy:
            engine.policy["class_verifier"]["weight"] = policy["weight"]
        if policy.get("epbd_fields"):
            engine.policy["epbd_fields"] = True
        results = []
        for row, original in zip(cases, wide, strict=True):
            catalog = engine.catalogs[row["version"]]
            role = (catalog_native_role(row["evidence"], catalog, rules.get(row["source_key"], ()))
                    if policy.get("role") else None)
            if role and policy["role"] == "exact":
                outcome = extract_features(real_product(row), row["version"], catalog, engine.model,
                                           role, row["locale"], row["evidence"], engine.policy["feature_margin"],
                                           use_feature_adapter=True,
                                           feature_evidence=engine.policy.get("feature_evidence"),
                                           feature_witness=engine.policy.get("feature_witness"))
                results.append(outcome)
                continue
            order = list(dict.fromkeys([role, *original]))[:len(original)] if role else original
            engine.search = FixedSearch({(row["version"], row["evidence"]): order})
            result = engine.result(real_product(row), row["version"])
            results.append(result)
        return results
    finally:
        engine.policy = reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    cfg = read_json(parser.parse_args().config)
    engine = Engine("cuda", cfg["candidate"])
    if engine.pointer["manifest_sha256"] != cfg["baseline_manifest"]:
        raise ValueError("Confirmed core release changed")
    memory = cfg.get("gpu_headroom_mib")
    cap = partial(wait_for_gpu, memory, cfg["gpu_wait_seconds"]) if memory else None
    engine.load_model(cuda_capacity=cap)
    rules = read_rules(cfg["roles"], engine.catalogs) if cfg.get("roles") else {}
    adapters = {}
    for policy in cfg["policies"].values():
        for slot in ("adapter", "retriever"):
            adapter = policy.get(slot)
            if not adapter:
                continue
            for path, expected in adapter["files"].items():
                if checksum(path) != expected:
                    raise ValueError("Scoped adapter weights changed")
            adapters[adapter["name"]] = adapter["path"]
    for name, path in adapters.items():
        engine.model.load_inference_adapter(path, name)
    reports = {}
    trained_indexes = {}
    start = monotonic()
    for spec in cfg["panels"]:
        clock = monotonic()
        name = spec["name"]
        rows = checked_rows(spec)
        for row in rows:
            row.setdefault("features_expected", {})
            row.setdefault("source_key", name)
        catalogs = {row["version"]: engine.catalogs[row["version"]] for row in rows}
        dense = DenseSearch(engine.model, catalogs, adapter="retrieval", stored_vectors=loaded_indexes(engine, catalogs))
        lexical = lexical_channels(engine.model, catalogs, rows)
        cases = retrieve(rows, lexical, rank_candidates(dense, rows))
        rankings = {None: cases}
        arms = {}
        policies = spec.get("arms", cfg["policies"])
        for arm in policies:
            policy = cfg["policies"][arm]
            retriever = policy.get("retriever", {}).get("name")
            if retriever not in rankings:
                if retriever not in trained_indexes:
                    trained_indexes[retriever] = DenseSearch(engine.model, engine.catalogs, adapter=retriever)
                trained = trained_indexes[retriever]
                rankings[retriever] = retrieve(rows, lexical, rank_candidates(trained, rows))
            inputs = rankings[retriever]
            menus = [row["menus"]["wide"] for row in inputs]
            values = branch(engine, inputs, menus, policy, rules)
            arms[arm] = measure(catalogs, inputs, values, spec.get("features"))
            arms[arm]["by_source"] = exact_strata(inputs, values, "source_key")
            if spec.get("by_class"):
                arms[arm]["by_class"] = exact_strata(inputs, values, "class_id")
            if spec.get("language_pairs"):
                arms[arm]["language_pairs"] = language_pairs(inputs, values)
            strata = arms[arm].get("language_pairs", arms[arm]["by_source"])
            print(name, arm, arms[arm]["runtime"], strata, flush=True)
        counts = Counter(row["source_key"] for row in rows)
        elapsed = monotonic() - clock
        reports[name] = {"cases": len(rows), "families": len({r["catalog_group"] for r in rows}),
                         "source_counts": counts, "seconds": elapsed, "paired_cases_per_minute": len(rows)*60/elapsed,
                         "arms": arms, "rows": cases}
        save_json(ARTIFACTS / f'{cfg["id"]}.json',
                  {"complete": len(reports) == len(cfg["panels"]), "panels": reports,
                   "seconds": monotonic()-start})


if __name__ == "__main__":
    main()
