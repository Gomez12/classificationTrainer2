"""Quantify how many new catalog categories enter an expanded shortlist."""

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
from teacher import FOLDER, PROGRESS, RELEASE, update_current


def proposals(row, search, roles, fields, vector_choices):
    name, details, traits = fields(row["evidence"])
    language = row["language"]

    def search_text(value):
        return [path for path, _ in search.retrieve(value, 80, language)] if value else []

    full = search_text(row["evidence"])
    title = search_text(name)
    item = search_text(" ".join(filter(None, (name, details[:200], traits))))
    technical = [path for path, _ in roles.rank(row["evidence"], language)]
    lexical = ranked_union(((1, full), (1.15, title), (1.2, item), (0.88, technical)))
    independent = vector_choices["agreement_append"][8:]
    direct = vector_choices["semantic_append"][8:]
    blended = ranked_union(((1, lexical), (0.55, independent), (0.28, direct)))
    return lexical, blended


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
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    valid = set(catalog.leaves)
    search = ProductSearch(catalog)
    roles = RoleRetrieval(catalog, search, "role_chars")
    total, cohorts = 0, {}
    last = started
    for name, cohort in config["cohorts"].items():
        old = {row["id"]: row["menus"] for row in normalized_rows(cohort["pilot"])}
        counters = defaultdict(lambda: defaultdict(Counter))
        reached = defaultdict(set)
        examples = defaultdict(list)

        def outcomes():
            nonlocal total, last
            for row in normalized_rows(cohort["panel"]):
                if monotonic() > stop:
                    raise TimeoutError("The multi-view width benchmark exceeded its bound")
                identity, expected = row["id"], row["expected"]
                previous = old.pop(identity)
                reference = previous["incumbent"]
                lexical, blended = proposals(row, search, roles, product_fields, previous)
                candidates = {"fused_eight": reference, "prior_lexical_ten": previous["lexical_append"],
                              "prior_semantic_agreement_ten": previous["agreement_append"]}
                for width in config["widths"]:
                    candidates[f"lexical_{width}"] = merge_menu(reference, lexical, width=width)
                    candidates[f"blended_{width}"] = merge_menu(reference, blended, width=width)
                for arm, menu in candidates.items():
                    if set(menu) - valid or len(menu) != len(set(menu)) or menu[:len(reference)] != reference:
                        raise ValueError("A protected shortlist widened to an invalid set of choices")
                    for scope in ("all", f"source::{row['source']}", f"language::{row['language']}"):
                        record_measure(counters[scope][arm], menu, reference, expected)
                    if expected and expected in menu:
                        reached[arm].add(expected)
                if expected and expected not in reference:
                    ranking = next((width for width in config["widths"] if expected in candidates[f"blended_{width}"]), None)
                    bucket = str(ranking or "missed")
                    if len(examples[bucket]) < 12:
                        examples[bucket].append({"id": identity, "expected": expected, "caption": catalog.nodes[expected]["nl-NL"],
                                                 "minimum_tested_width": ranking, "evidence": row["evidence"][:350]})
                total += 1
                if monotonic() - last >= 30:
                    last = monotonic()
                    update_current(phase=f"Audited shortlist widths across {total:,} independent articles",
                                   hill_metrics={"paired cases": total}, device="cpu")
                yield {"id": identity, "menus": candidates}

        trace = persist(FOLDER / f"{config['id']}-{name}-menus.jsonl.gz", outcomes())
        if old:
            raise ValueError("The width benchmark did not compare all frozen products")
        cohorts[name] = {"menus": trace, "metrics": counters, "examples": examples,
                         "distinct_classes": {key: len(leaves) for key, leaves in reached.items()}}
    report = {"catalog": catalog.version, "cases": total, "seconds": monotonic() - started, "cohorts": cohorts}
    result = FOLDER / f"{config['id']}.json"
    write_json(result, report)
    update_current(phase=f"Measured distinct class reach at each width across {total:,} products",
                   hill_metrics={n: data["distinct_classes"] for n, data in cohorts.items()},
                   provenance={"path": result.relative_to(ROOT).as_posix(), "sha256": digest(result)}, device="cpu")


if __name__ == "__main__":
    main()
