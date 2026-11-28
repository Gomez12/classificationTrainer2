"""Update class-level direct evidence using current, checked model decisions."""

import argparse
from collections import Counter, defaultdict
from html import escape
import os
from pathlib import Path
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from framework.reporting.html import render, table
from hill_catalog_coverage_inventory import source_rows
from hill_model import assert_inputs
from teacher import FOLDER, TASK, update_current


def outcomes(traces, official):
    tested = defaultdict(list)
    seen = set()
    for trace in traces:
        for row in source_rows(trace):
            target, menu, predicted = row["expected"], row["menu"], row["prediction"]
            measurement = trace["path"], trace.get("arm"), row["id"]
            if measurement in seen or len(set(menu)) != len(menu) or set(menu) - official:
                raise ValueError("A model evidence trace has repeated products or invalid choices")
            seen.add(measurement)
            if predicted and predicted not in menu:
                raise ValueError("A new class decision is outside the frozen shortlist")
            if target:
                if target not in official:
                    raise ValueError("A measured target does not exist in the official catalog")
                tested[target].append({
                    "source": trace["path"], "arm": trace.get("arm"), "case_id": row["id"],
                    "scope": trace["scope"], "locale": row["fixture_language"], "exact": predicted == target,
                    "offered": target in menu, "decision": predicted,
                })
    return tested


def combine(previous, tested):
    for row in previous:
        records = tested.get(row["path"], [])
        now_exact = any(entry["exact"] for entry in records)
        yield {**row, "previously_observed_exact": row["observed_exact"],
               "observed_exact": row["observed_exact"] or now_exact,
               **({"additional_model_evidence": records} if records else {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    prior = read_json(ROOT / config["prior"]["path"])
    previous = list(normalized_rows(prior["per_leaf"]))
    official = {row["path"] for row in previous}
    if len(official) != len(previous) or not all(row["exact_option_offered"] for row in previous):
        raise ValueError("The preceding class inventory is incomplete or duplicated")
    checked = outcomes(config["traces"], official)
    joined = list(combine(previous, checked))
    path = FOLDER / f"{config['id']}.json"
    per_leaf = persist(path.with_suffix(".jsonl.gz"), joined)
    branches, evidence_by_scope = defaultdict(Counter), defaultdict(set)
    for row in joined:
        bucket = branches[row["hierarchy_nl"][0]]
        exact = row["observed_exact"]
        new = exact and not row["previously_observed_exact"]
        bucket.update({"tested": 1, "exact_before": row["previously_observed_exact"], "exact": exact,
                       "newly_exact": new, "remaining": not exact})
        if new:
            for case in row["additional_model_evidence"]:
                if case["exact"]:
                    evidence_by_scope[case["scope"]].add(row["path"])
    total = sum(entry["exact"] for entry in branches.values())
    added = sum(entry["newly_exact"] for entry in branches.values())
    before = prior["coverage"]["distinct exact choices"]
    remaining = len(joined) - total
    if total - before != added or not (0 <= total <= len(joined)):
        raise ValueError("The exact class reconciliation does not match the archive")
    remaining_families = len({row["path"].rpartition("/")[0] for row in joined if not row["observed_exact"]})
    summary = {**prior["coverage"], "previous distinct exact choices": before, "additional exact choices": added,
               "distinct exact choices": total, "paths without an exact choice": remaining,
               "families with remaining misses": remaining_families}
    name = config["page_name"]
    if Path(name).name != name or Path(name).suffix != ".html":
        raise ValueError("The current coverage artifact requires an HTML filename")
    page = TASK / "deliverables/CurrentState" / name
    def relative(target):
        return escape(os.path.relpath(ROOT / target, page.parent), quote=True)

    render(page, "EZ-base direct model coverage", f"Catalog revision {prior['catalog']}", [
        ("Measured coverage", table(("Measure", "Level-four classes"), [
            ("All tested and offered", f"{len(joined):,}"), ("Observed exact before this session", f"{before:,}"),
            ("New distinct exact choices", f"{added:,}"), ("Observed exact", f"{total:,}"),
            ("Remaining classes without an exact choice", f"{remaining:,}")
        ]) + "<p>These figures count each class once across catalog-shaped model probes. "
        "Matched validation and supplier accuracy are reported in the Teacher session report.</p>"),
        ("Department breakdown", table(("Department", "Tested", "Prior exact", "New exact", "Exact total", "Remaining"), [
            (name, stats["tested"], stats["exact_before"], stats["newly_exact"], stats["exact"], stats["remaining"])
            for name, stats in sorted(branches.items())
        ])),
        ("Reproducible evidence", f'<p><a href="{relative(per_leaf["path"])}">Download per-class JSON Lines (gzip)</a></p>'
         f'<p><a href="{relative(prior["page"]["path"])}">View previous coverage evidence</a></p>')
    ])
    output = {"catalog": prior["catalog"], "prior": config["prior"], "coverage": summary, "per_leaf": per_leaf,
              "departments": branches, "new_distinct_exact_by_scope": {
                  key: len(values) for key, values in evidence_by_scope.items()},
              "source_traces": config["traces"], "page": {"path": page.relative_to(ROOT).as_posix(), "sha256": digest(page)},
              "new_model_forwards": 0, "seconds": monotonic() - started}
    write_json(path, output)
    update_current(phase=f"Verified direct exact outcomes for {total:,} of {len(joined):,} classes",
                   hill_metrics=summary, device="cpu",
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)})


if __name__ == "__main__":
    main()
