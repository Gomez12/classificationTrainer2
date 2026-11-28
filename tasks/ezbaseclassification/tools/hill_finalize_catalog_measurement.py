"""Reconcile direct and supplemental per-class measurements for the pinned catalog."""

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


def verified_supplement(manifest, leaves):
    cases = {row["id"]: row for row in normalized_rows(manifest["evidence"])}
    trace = {key: value for key, value in manifest["trace"].items() if key != "arm"}
    seen, targets = set(), {}
    controls = 0
    for item in source_rows(trace):
        after = item["candidate"]
        key, path = after["id"], after["expected"]
        case = cases[key]
        menu = case["candidate_menu"]
        if (key in seen or case["evidence"] != item["evidence"] or after["menu"] != menu or set(menu) - leaves or
                any(case[field] != after[field] for field in ("group", "expected", "language", "format")) or
                (after["prediction"] and after["prediction"] not in menu)):
            raise ValueError("A supplemental case differs from its verified model evidence")
        seen.add(key)
        if not path:
            controls += 1
            continue
        if path in targets or path not in menu:
            raise ValueError("An originally omitted path is not uniquely represented in the supplemental menu")
        targets[path] = {"id": key, "original_scope": case["scope_evidence"], "prediction": after["prediction"],
                         "outcome": "exact" if after["prediction"] == path else "wrong" if after["prediction"] else "review"}
    if seen != cases.keys() or controls != manifest["candidate"]["controls"]:
        raise ValueError("The recorded supplemental run is incomplete")
    return targets


def reconcile(original, supplement):
    rows = list(normalized_rows(original["per_leaf"]))
    leaves = {row["path"] for row in rows}
    if len(rows) != len(leaves) or len(leaves) != original["overall"]["official leaves"]:
        raise ValueError("The per-leaf catalog evidence is incomplete")
    targets = verified_supplement(supplement, leaves)
    counts = Counter()
    departments = defaultdict(Counter)
    missed_families = set()
    for row in rows:
        path = row["path"]
        independent, diagnostic = row["independent_model"], row["diagnostic_model"]
        if row["catalog"] != original["catalog"] or not row["structured_conformance"] or bool(independent) == bool(diagnostic):
            raise ValueError("A path is missing a unique direct measurement in the pinned version")
        measured = independent or diagnostic
        supplemental = targets.get(path)
        offered, exact = bool(measured.get("offered")), bool(measured.get("exact"))
        if bool(supplemental) == offered:
            raise ValueError("Supplemental coverage differs from the originally missing exact options")
        combined = exact or bool(supplemental and supplemental["outcome"] == "exact")
        row.update(supplemental_model=supplemental, exact_option_offered=True, observed_exact=combined)
        counts.update({"paths tested": 1, "independent paths": bool(independent), "diagnostic paths": bool(diagnostic),
                       "original exact choices": exact, "original options offered": offered,
                       "supplementally tested paths": bool(supplemental), "new supplemental exact choices": combined and not exact,
                       "options offered in all evidence": 1, "distinct exact choices": combined,
                       "paths without an exact choice": not combined})
        departments[row["hierarchy_nl"][0]].update({"tested": 1, "exact": combined, "without exact": not combined})
        if not combined:
            missed_families.add(path.rpartition("/")[0])
    counts["families tested"] = len({path.rpartition("/")[0] for path in leaves})
    counts["families with remaining misses"] = len(missed_families)
    if (counts["options offered in all evidence"] != supplement["distinct_paths_offered"] or
            counts["original exact choices"] != original["overall"]["distinct model exact leaves"] or
            counts["original options offered"] != supplement["original_paths_offered"] or
            counts["new supplemental exact choices"] != supplement["candidate"]["correct"]):
        raise ValueError("The combined catalog counts differ from their verified source measurements")
    return rows, counts, departments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    original, supplement = (read_json(ROOT / config[key]["path"]) for key in ("original", "supplement"))
    if original["catalog"] != supplement["catalog"] or supplement["linked_catalog_inventory"] != config["original"]:
        raise ValueError("The prior coverage manifests refer to different catalogs or evidence snapshots")
    rows, counts, departments = reconcile(original, supplement)
    result = FOLDER / f"{config['id']}.json"
    evidence = persist(result.with_suffix(".jsonl.gz"), rows)
    page = TASK / "deliverables/CurrentState/catalog-coverage-verified-all-20261128.html"
    original_link = escape(os.path.relpath(ROOT / original["page"]["path"], page.parent), quote=True)
    full_link = escape(os.path.relpath(ROOT / evidence["path"], page.parent), quote=True)
    render(page, "EZ-base catalog test coverage", f"Direct and supplemental model evidence for {original['catalog']}.", [
        ("Measured coverage", table(("Measure", "Count"),
                                    [(name, f"{value:,}") for name, value in counts.items()]) +
         "<p>These catalog-grounded measurements include held-out families and separately tracked diagnostics. "
         "Reviewed supplier items provide the production-facing quality evidence.</p>"),
        ("Coverage by department", table(("Department", "Tested", "Exact at least once", "Without an exact result"),
                                         [(name, values["tested"], values["exact"], values["without exact"])
                                          for name, values in sorted(departments.items())])),
        ("Recorded evidence", f"<p><a href='{original_link}'>Direct measurement detail</a></p>"
         f"<p><a href='{full_link}'>Combined per-category evidence</a> (gzip-compressed JSON Lines)</p>"),
    ])
    write_json(result, {"catalog": original["catalog"], "original": config["original"], "supplement": config["supplement"],
                        "per_leaf": evidence, "coverage": counts, "departments": departments,
                        "page": {"path": page.relative_to(ROOT).as_posix(), "sha256": digest(page)},
                        "new_model_forwards": 0, "seconds": monotonic() - started})
    update_current(phase="Verified direct and supplemental model evidence for every current catalog path",
                   hill_metrics=dict(counts), device="cpu",
                   provenance={"path": result.relative_to(ROOT).as_posix(), "sha256": digest(result)})


if __name__ == "__main__":
    main()
