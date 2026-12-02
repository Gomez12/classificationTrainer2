"""Recheck the audited workbook panel through WebTest's real retrieval entry point."""

import argparse
from functools import partial
from time import monotonic

import torch

from deliverables.WebTest.server import Engine
from tools.evaluate_runtime import summary
from tools.gpu_capacity import wait_for_gpu
from tools.half_confirmation import audited_feature_metrics
from tools.ordered_breadth_eval import real_product
from tools.prepare_cases import ARTIFACTS
from tools.retrieval_session import checked_rows, read_json, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    cfg = read_json(parser.parse_args().config)
    capacity = partial(wait_for_gpu, cfg["gpu_headroom_mib"], cfg["gpu_wait_seconds"])
    reports = {}
    started = monotonic()
    for label, spec in cfg["arms"].items():
        engine = Engine("cuda", spec["candidate"])
        if engine.pointer["manifest_sha256"] != spec["baseline_manifest"]:
            raise ValueError("An installed release changed")
        rows = sorted(checked_rows(spec["panel"]), key=lambda row: row["version"])
        current = monotonic()
        engine.load_model(cuda_capacity=capacity)
        results = []
        for row in rows:
            version = row["version"]
            engine.prepare(version)
            results.append(engine.result(real_product(row), version))
        out = summary(rows, results, engine.catalogs)
        out.pop("offered", None)
        out["audited_features"] = audited_feature_metrics(rows, results)
        if out["valid"] != len(rows):
            raise ValueError("Installed WebTest produced invalid catalog results")
        reports[label] = {"runtime": out, "seconds": monotonic() - current, "outcomes": results, "rows": rows}
        print(label, out, flush=True)
        save_json(ARTIFACTS / f'{cfg["id"]}.json', {"arms": reports, "seconds": monotonic() - started,
                                                  "complete": len(reports) == len(cfg["arms"])})
        del engine
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
