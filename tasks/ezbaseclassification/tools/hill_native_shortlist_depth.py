"""Trace reviewed source categories through independent retrieval views and shortlist widths."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from hill_multiview_menus import diverse_completion, ranked_union
from hill_native_retrieval import merge_menu
from hill_panels import menu_views
from teacher import FOLDER, RELEASE, update_current


def search_views(row, index, lexical, roles, terms, evidence_terms, product_fields):
    evidence, language = row["evidence"], row["language"]
    names, details, _ = product_fields(evidence)
    typed = menu_views(index, row, terms, evidence_terms)
    queries = {"full_text": evidence, "title": f"Name: {names}" if names else "",
               "description": f"Description: {details[:240]}" if details else ""}
    return {
        **{key: [path for path, _ in lexical.retrieve(query, 48, language)] if query else []
           for key, query in queries.items()},
        "roles": [path for path, _ in roles.rank(evidence, language)[:48]],
        "weighted_product_fields": typed["sale_field_weights"],
    }


def update(stats, expected, reference, menu):
    stats["records"] += 1
    stats["changed_menus"] += reference != menu
    if expected:
        family = expected.rpartition("/")[0]
        present = expected in menu
        stats.update({"eligible": 1, "exact_offered": present,
                      "family_offered": any(path.rpartition("/")[0] == family for path in menu),
                      "gains": present and expected not in reference, "losses": expected in reference and not present})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    valid = set(catalog.leaves)
    index, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    totals = defaultdict(Counter)
    by_panel = defaultdict(lambda: defaultdict(Counter))
    failures = Counter()
    groups = set()
    records = []
    for name, panel in config["panels"].items():
        for row in normalized_rows(panel):
            identity = row["id"]
            expected, reference = row["expected"], row["menu"]
            if identity in groups or set(reference) - valid or (expected and expected not in valid):
                raise ValueError(f"Unexpected duplicate or unverified catalog path in {identity}")
            groups.add(identity)
            views = search_views(row, index, lexical, roles, terms, evidence_terms, product_fields)
            fused = ranked_union(((1, reference), *((1, view[:24]) for view in views.values())))
            weight_by_view = {key: candidates[:24] for key, candidates in views.items()}
            menus = {
                "reference": reference,
                "fused_8": fused[:8],
                "preserve_first_4_fused_8": merge_menu(reference[:4], fused),
                "preserve_first_4_diverse_8": diverse_completion(reference[:4], fused, 8),
                "preserve_reference_fused_16": merge_menu(reference, fused, width=16),
                "independent_union_24": merge_menu(reference, *weight_by_view.values(), width=128),
                "independent_union_48": merge_menu(reference, *views.values(), width=256),
            }
            for variant, menu in menus.items():
                if set(menu) - valid or len(menu) != len(set(menu)):
                    raise ValueError(f"Unverified candidate in {identity}: {variant}")
                update(totals[variant], expected, reference, menu)
                update(by_panel[name][variant], expected, reference, menu)
            ranks = {view: options.index(expected) + 1 for view, options in views.items() if expected in options}
            if expected and expected not in reference:
                if expected in fused[:8]:
                    failure = "visible after broad view fusion"
                elif ranks:
                    failure = "available in an independent view below the short menu"
                else:
                    failure = "absent from deep views"
                failures[failure] += 1
            else:
                failure = None
            records.append({**row, "panel": name, "candidate_views": views, "menus": menus,
                            "expected_view_ranks": ranks, "missing_reference_reason": failure})
            if len(records) % 25 == 0:
                update_current(phase=f"Traced candidate ranks for {len(records)} reviewed supplier views",
                               hill_metrics={"reviewed input views": len(records)}, device="cpu")
    trace = persist(FOLDER / f"{config['id']}-ranked-views.jsonl.gz", records)
    report = {"catalog": catalog.version, "records": len(records), "metrics": totals, "panels": by_panel,
              "missing_reference_causes": failures, "ranked_views": trace, "new_model_forwards": 0,
              "seconds": monotonic() - started}
    path = FOLDER / f"{config['id']}.json"
    write_json(path, report)
    update_current(phase=f"Measured matched menu coverage on {len(records)} reviewed supplier views",
                   hill_metrics={key: stats["exact_offered"] for key, stats in totals.items()},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
