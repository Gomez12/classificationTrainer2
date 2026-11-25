"""Reconstruct a stopped sweep receipt from its durable, verified trace prefix."""

import argparse
from collections import Counter, defaultdict
from itertools import islice
import json
from math import isfinite
from pathlib import Path
import sys

from baseline import summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_model_sweep import breakdown
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs
from hill_rank_margin import choose
from teacher import FOLDER, PROGRESS, RELEASE, TASK


def recover(config):
    assert_inputs(config)
    journal = read_json(TASK / "experiments" / "runs" / f"{config['id']}.json")
    if journal["status"] not in {"wall_deadline_reached", "budget_exhausted", "interrupted"}:
        raise ValueError("Recovery requires a stopped sweep")
    if read_json(PROGRESS)["status"] == "running":
        raise ValueError("The active run may still be writing")
    for file, checksum in config["implementations"].items():
        if digest(TASK / file) != checksum:
            raise ValueError(f"Sweep implementation changed: {file}")
    sys.path[:0] = [str(TASK / "deliverables"), str(RELEASE)]
    from agenttrained.runtime.catalog_locale import CatalogChoiceLocale
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    valid = set(catalog.leaves)
    locale_resolver = CatalogChoiceLocale(catalog)
    trace = FOLDER / f"{config['id']}.jsonl"
    with trace.open(encoding="utf-8") as stream:
        results = [json.loads(line) for line in stream]
    if not results or len(results) > config["target_records"]:
        raise ValueError("The stopped trace has an invalid number of outcomes")
    start = config["start_at"]
    end = start + len(results)
    frozen = list(normalized_rows(config["plan"]))
    source = list(islice(frozen, start, end))
    fields = ("id", "group", "expected", "kind", "format", "language", "fixture_language", "menu", "role", "source")
    if len({row["id"] for row in results}) != len(results):
        raise ValueError("The stopped trace repeats a case")
    verify_panel_exposure({row["id"]: row for row in source}, verify_checkpoint(config["adapter"]))
    decisions = Counter()
    examples = defaultdict(list)
    for index, (row, saved) in enumerate(zip(source, results, strict=True), start=start):
        if saved["case_index"] != index or any(row[key] != saved[key] for key in fields):
            raise ValueError(f"Trace identity changed at index {index}")
        locale = config.get("typed_choice_locale")
        prompt_locale = row["language"]
        if prompt_locale == "und" and locale and locale_resolver.match(row["evidence"]) == locale:
            prompt_locale = locale
        if saved["choice_locale"] != prompt_locale or not isfinite(saved["seconds"]) or saved["seconds"] < 0:
            raise ValueError(f"Trace metadata changed at index {index}")
        expected, issued, menu = row["expected"], saved["prediction"], row["menu"]
        if set(menu) - valid or (expected and expected not in valid) or (issued and issued not in menu):
            raise ValueError(f"Invalid catalog path at index {index}")
        if menu and (not all(isfinite(value) for value in saved["scores"].values())
                     or choose(saved, config["rank_margins"])["prediction"] != issued):
            raise ValueError(f"Trace prediction no longer matches the decision rule at index {index}")
        if not expected:
            reason = "invalid ambiguity issue" if issued else "correct review"
        elif issued == expected:
            reason = "correct exact"
        elif expected not in menu:
            reason = "missing expected option"
        else:
            reason = "wrong category issued" if issued else "exact case reviewed"
        decisions[reason] += 1
        if reason not in {"correct exact", "correct review"} and len(examples[reason]) < 20:
            examples[reason].append({"id": row["id"], "expected": expected, "prediction": issued,
                                     "role": row["role"], "menu": menu, "evidence": row["evidence"][:400]})
    return {"catalog": catalog.version, "model": config["adapter"], "plan": config["plan"],
            "plan_exact": sum(bool(row["expected"]) for row in frozen), "range": [start, end],
            "requested_in_slice": config["target_records"], "recovered": True, "run_status": journal["status"],
            "typed_choice_locale": config.get("typed_choice_locale"),
            "typed_locale_cases": sum(row["choice_locale"] != row["language"] for row in results),
            "distinct_families": len({row["group"] for row in results}), "stats": summarize(results),
            "decisions": decisions, "breakdowns": breakdown(results), "examples": examples,
            "trace": {"path": trace.relative_to(ROOT).as_posix(), "sha256": digest(trace)},
            "seconds": journal["elapsed_seconds"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    path = FOLDER / f"{config['id']}.json"
    if path.exists():
        raise FileExistsError(path)
    write_json(path, recover(config))


if __name__ == "__main__":
    main()
