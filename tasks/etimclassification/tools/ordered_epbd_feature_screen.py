"""Compare source-bound EPBD features while keeping product class decisions fixed."""

import argparse
from functools import partial
from time import monotonic

from deliverables.WebTest.server import Engine
from runtime.epbd import feature_text
from runtime.infer import extract_features
from tools.gpu_capacity import wait_for_gpu
from tools.ordered_breadth_eval import real_product
from tools.ordered_evaluate import measure
from tools.retrieval_session import ARTIFACTS, checksum, read_json, save_json


def feature_results(engine, cases, classes, enriched):
    results = []
    for row, output in zip(cases, classes, strict=True):
        if not output["class_id"]:
            results.append(output)
            continue
        release = row["version"]
        product = real_product(row)
        evidence = feature_text(product, row["locale"], row["evidence"]) if enriched else row["evidence"]
        results.append(extract_features(
            product, release, engine.catalogs[release], engine.model, output["class_id"], row["locale"],
            evidence, engine.policy["feature_margin"], use_feature_adapter=True,
            feature_evidence=engine.policy.get("feature_evidence"),
            feature_witness=engine.policy.get("feature_witness"),
        ))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    cfg = read_json(parser.parse_args().config)
    path = ARTIFACTS / cfg["class_report"]["path"]
    if checksum(path) != cfg["class_report"]["sha256"]:
        raise ValueError("Fixed development outputs changed")
    reference = read_json(path)
    if not reference["complete"]:
        raise ValueError("Classification development is incomplete")
    panel = reference["panels"][cfg["panel"]]
    cases = panel["rows"]
    selected = [cfg["arms_by_sheet"].get(row["source"].rpartition("!")[2], "incumbent") for row in cases]
    fixed = [panel["arms"][arm]["outcomes"][i] for i, arm in enumerate(selected)]
    engine = Engine("cuda", cfg["candidate"])
    if engine.pointer["manifest_sha256"] != cfg["baseline_manifest"]:
        raise ValueError("Confirmed core release changed")
    capacity = partial(wait_for_gpu, cfg["gpu_headroom_mib"], cfg["gpu_wait_seconds"])
    engine.load_model(cuda_capacity=capacity)
    clock = monotonic()
    outcomes = feature_results(engine, cases, fixed, True)
    oracle = [{"class_id": row["class_id"]} for row in cases]
    raw_oracle = feature_results(engine, cases, oracle, False)
    typed_oracle = feature_results(engine, cases, oracle, True)
    results = {
        "incumbent": measure(engine.catalogs, cases, fixed, True),
        "bound_fields": measure(engine.catalogs, cases, outcomes, True),
        "known_class": measure(engine.catalogs, cases, raw_oracle, True),
        "known_class_bound_fields": measure(engine.catalogs, cases, typed_oracle, True),
    }
    elapsed = monotonic() - clock
    data = {**panel, "arms": results, "seconds": elapsed, "paired_cases_per_minute": len(cases) * 60 / elapsed}
    report = {"complete": True, "panels": {cfg["panel"]: data}, "seconds": elapsed}
    save_json(ARTIFACTS / f'{cfg["id"]}.json', report)
    for arm, item in results.items():
        print(arm, item["runtime"]["audited_features"], flush=True)


if __name__ == "__main__":
    main()
