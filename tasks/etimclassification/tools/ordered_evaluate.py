"""Compare class policies through versioned ETIM WebTest outputs."""

import argparse
from functools import partial
from collections import Counter
from time import monotonic

from deliverables.WebTest.server import Engine
from runtime.dense import DenseSearch
from runtime.infer import error_result, extract_features
from tools.embedding_confirmation import exact_strata, loaded_indexes, run_outcomes
from tools.embedding_session import lexical_channels, rank_candidates, retrieve
from tools.evaluate_runtime import summary
from tools.gpu_capacity import wait_for_gpu
from tools.half_confirmation import audited_feature_metrics
from tools.ordered_anchors import load_anchors, title_anchor
from tools.prepare_cases import ARTIFACTS
from tools.retrieval_session import checked_rows, checksum, read_json, save_json


def product(row):
    return {"product_id": row["id"], "source": row["source"], "ordinal": 1,
            "supplier_id": row.get("supplier_id"), "evidence": {row["locale"]: row["evidence"]}}


def extract(engine, row, code):
    version = row["version"]
    return extract_features(product(row), version, engine.catalogs[version], engine.model, code, row["locale"],
                            row["evidence"], engine.policy["feature_margin"], use_feature_adapter=True,
                            expanded_numeric=engine.policy.get("expanded_numeric", False))


def measure(catalogs, cases, outcomes, features):
    scored = [{**r, "measured_menu": r["menus"]["wide"]} for r in cases]
    totals = summary(scored, outcomes, catalogs)
    if features:
        totals["audited_features"] = audited_feature_metrics(cases, outcomes)
    return {"runtime": totals, "by_version": exact_strata(cases, outcomes, "version"),
            "by_locale": exact_strata(cases, outcomes, "locale"), "outcomes": outcomes}


def hybrid_results(engine, cases, title_results, verifier, panel):
    from tools.ordered_verify import released_scores, score_blends, scores

    if panel not in verifier["panels"]:
        return None
    indexes = [i for i, row in enumerate(cases) if not row["anchor"] and len(row["decision_menu"]) > 1]
    if not indexes:
        return title_results.copy()
    eligible = [cases[i] for i in indexes]
    previous_scores = released_scores(engine, eligible)
    proposed_scores = scores(engine, eligible, verifier["width"], verifier["batch_size"], rank_odds=True)
    results = title_results.copy()
    for i, row, old_score, proposed in zip(indexes, eligible, previous_scores, proposed_scores, strict=True):
        predicted = score_blends(row, proposed, old_score, engine.policy["class_margin"])[verifier["blend"]]
        if predicted == results[i]["class_id"]:
            continue
        results[i] = (extract(engine, row, predicted) if predicted else
                      error_result(product(row), row["version"], "uncertain_class", status="abstained"))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    cfg = read_json(parser.parse_args().config)
    engine = Engine("cuda", cfg["candidate"])
    if engine.pointer["manifest_sha256"] != cfg["baseline_manifest"]:
        raise ValueError("The released WebTest manifest changed")
    started = monotonic()
    memory = cfg.get("gpu_headroom_mib")
    capacity = partial(wait_for_gpu, memory, cfg["gpu_wait_seconds"]) if memory else None
    engine.load_model(cuda_capacity=capacity)
    engine.policy["search"] = "original"
    verifier = cfg.get("verifier")
    if verifier:
        for path, expected in verifier["files"].items():
            if checksum(path) != expected:
                raise ValueError("Verifier checkpoint changed")
        engine.model.load_inference_adapter(verifier["directory"], "verifier")
    rules = load_anchors(cfg["anchors"], engine.catalogs)
    output = {}
    for spec in cfg["panels"]:
        name = spec["name"]
        clock = monotonic()
        rows = checked_rows(spec)
        for row in rows:
            row["evidence"] = row["evidence"][:720]
            row.setdefault("features_expected", {})
        catalogs = {r["version"]: engine.catalogs[r["version"]] for r in rows}
        search = DenseSearch(engine.model, catalogs, adapter="retrieval", stored_vectors=loaded_indexes(engine, catalogs))
        lexical = lexical_channels(engine.model, catalogs, rows)
        cases = retrieve(rows, lexical, rank_candidates(search, rows))
        baseline = run_outcomes(engine, cases, trace=True)
        challenger = []
        change = Counter()
        for row, previous in zip(cases, baseline, strict=True):
            pool = row["menus"]["wide"]
            eligible = catalogs[row["version"]]["Class"] if cfg.get("anchor_scope") == "catalog" else pool
            anchor = title_anchor(row["locale"], row["evidence"], eligible, rules,
                                  secondary=cfg.get("secondary_title", False))
            result = extract(engine, row, anchor) if anchor and anchor != previous["class_id"] else previous
            challenger.append(result)
            row["anchor"] = anchor
            before = previous["class_id"] == row["class_id"]
            after = result["class_id"] == row["class_id"]
            change.update(triggered=anchor is not None, changed=result["class_id"] != previous["class_id"],
                          gained=after and not before, lost=before and not after,
                          anchored_outside=anchor is not None and anchor not in pool)
        outcomes = {"incumbent": baseline, "challenger": challenger}
        hybrid = hybrid_results(engine, cases, challenger, verifier, name) if verifier else None
        if hybrid is not None:
            outcomes["title_and_verifier"] = hybrid
        seconds = monotonic() - clock
        output[name] = {"cases":len(cases),"families":len({r["catalog_group"] for r in cases}),
                        "seconds": seconds, "paired_cases_per_minute": len(cases) * 60 / seconds,
                        "paired_changes": dict(change), "rows": cases,
                        "arms": {arm: measure(catalogs, cases, predictions, spec.get("features"))
                                 for arm, predictions in outcomes.items()}}
        print(name, {"changes": change, "paired_cases_per_minute":len(cases) * 60 / seconds,
                     "metrics": {k: v["runtime"] for k,v in output[name]["arms"].items()}}, flush=True)
        save_json(ARTIFACTS / (cfg["id"] + ".json"),
                  {"panels": output, "complete": len(output) == len(cfg["panels"]), "seconds": monotonic()-started})


if __name__ == "__main__":
    main()
