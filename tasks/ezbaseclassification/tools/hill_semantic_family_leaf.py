"""Recover validated leaf options by reconciling learned families with deeper lexical hits."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import ranked_union, record_measure
from hill_native_retrieval import merge_menu
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current


def leaf_options(row, original, family_rank, search, product_fields):
    evidence, language = row["evidence"], row["language"]
    title, description, traits = product_fields(evidence)
    short = ". ".join(part for part in (title, traits) if part) if title else description[:160]
    title_candidates = [leaf for leaf, _ in search.retrieve(short, 72, language)] if short else []
    evidence_candidates = [leaf for leaf, _ in search.retrieve(evidence, 96, language)]
    lexical = ranked_union(((1, evidence_candidates), (1.2, title_candidates)))
    ranked_families = {family: rank for rank, (family, _) in enumerate(family_rank, 1)}
    original_families = {leaf.rpartition("/")[0] for leaf in original}
    absent, present = [], []
    for lexical_rank, leaf in enumerate(lexical, 1):
        family = leaf.rpartition("/")[0]
        if leaf in original or family not in ranked_families:
            continue
        results = present if family in original_families else absent
        weight = 1 / (5 + lexical_rank) + 0.65 / (5 + ranked_families[family])
        results.append((-weight, leaf))
    one = [leaf for _, leaf in sorted(absent)[:1]]
    sibling = [leaf for _, leaf in sorted(present)[:1]]
    fallback = [leaf for leaf in lexical if leaf not in original][:1]
    return (lexical, {"fused_eight": original, "lexical_reserve_one": merge_menu(original[:7], fallback, original),
                      "family_consensus_reserve": merge_menu(original[:7], one, original),
                      "joint_consensus_reserve": merge_menu(original[:6], one, sibling, original),
                      "joint_consensus_append": merge_menu(original, one, sibling, width=10)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=30)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.retrieval import ProductSearch
    from runtime.role_retrieval import product_fields

    catalog = Catalog(CATALOG)
    leaves = set(catalog.leaves)
    search = ProductSearch(catalog)
    results = {}
    total = 0
    last_report = started
    for name, cohort in config["cohorts"].items():
        index = {row["id"]: row for row in normalized_rows(cohort["rankings"])}
        metrics, diagnostics = defaultdict(lambda: defaultdict(Counter)), Counter()
        examples, results_rows = [], []
        for row in normalized_rows(cohort["panel"]):
            if monotonic() >= stop:
                raise TimeoutError("The paired semantic and lexical comparison exceeded its bound")
            identity = row["id"]
            match = index[identity]
            base = match["menus"]["fused_eight"]
            family_rank = match["rankings"][config["semantic_view"]]
            lexical, choices = leaf_options(row, base, family_rank, search, product_fields)
            expected = row["expected"]
            for policy, menu in choices.items():
                if set(menu) - leaves or len(set(menu)) != len(menu):
                    raise ValueError("A semantic family proposal yielded an invalid catalog leaf")
                for group in ("all", f"source::{row['source']}", f"language::{row['language']}"):
                    m = metrics[group][policy]
                    record_measure(m, menu, base, expected)
                    m["changed"] += menu != base
            if expected and expected not in base:
                diagnostics["missing exact"] += 1
                diagnostics["exact in deep lexical"] += expected in lexical
                family = expected.rpartition("/")[0]
                families = {path for path, _ in family_rank}
                diagnostics["exact in deep lexical and family in semantic top twenty"] += expected in lexical and family in families
                diagnostics["family in semantic top twenty"] += family in families
                rescued = [policy for policy, menu in choices.items() if expected in menu]
                if rescued and len(examples) < 18:
                    examples.append({"id": identity, "expected": expected, "policies_recovering_leaf": rescued,
                                     "source": row["source"], "deep_lexical_rank": lexical.index(expected) + 1})
            results_rows.append({"id": identity, "menus": choices})
            total += 1
            if monotonic() - last_report > 30:
                last_report = monotonic()
                update_current(phase=f"Checked semantic family and lexical leaf agreement on {total} records",
                               hill_metrics={"paired shortlist checks": total}, device="cpu")
        if len(results_rows) != len(index) or {row["id"] for row in results_rows} != index.keys():
            raise ValueError("The compared menus failed to preserve matched product identity")
        results[name] = {"metrics": metrics, "diagnostics": diagnostics, "examples": examples,
                         "menus": persist(FOLDER / f"{config['id']}-{name}-menus.jsonl.gz", results_rows)}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"cohorts": results, "seconds": monotonic() - started})
    update_current(phase="Measured exact leaf recovery after combining semantic and lexical evidence",
                   hill_metrics={"paired shortlist checks": total}, device="cpu",
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
