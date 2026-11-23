"""Measure broader native shortlist coverage with independent catalog query views."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from hill_native_retrieval import merge_menu
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current


def ranked_union(views):
    scores = Counter()
    for weight, candidates in views:
        for rank, leaf in enumerate(candidates, 1):
            scores[leaf] += weight / (4 + rank)
    return sorted(scores, key=lambda leaf: (-scores[leaf], leaf))


def diverse_completion(protected, candidates, width):
    menu = list(protected)
    families = {leaf.rpartition("/")[0] for leaf in menu}
    for leaf in candidates:
        family = leaf.rpartition("/")[0]
        if family not in families:
            menu.append(leaf)
            families.add(family)
            if len(menu) >= width:
                break
    return merge_menu(menu, candidates, width=width)


def candidate_menus(row, frozen, lexical, role, product_fields):
    evidence, language = row["evidence"], row["language"]
    original, fields = frozen["first_four_preserved"], frozen["sale_field_weights"]
    full = [path for path, _ in lexical.retrieve(evidence, 24, language)]
    names, details, _ = product_fields(evidence)
    title = [path for path, _ in lexical.retrieve(f"Name: {names}", 24, language)] if names else []
    detail = [path for path, _ in lexical.retrieve(f"Description: {details[:240]}", 24, language)] if details else []
    roles = [path for path, _ in role.rank(evidence, language)[:24]]
    fused = ranked_union(((1, original), (1, fields), (1, full), (1.25, title), (1, detail), (1.2, roles)))
    return {
        "reference_eight": original,
        "previous_twelve": merge_menu(original, fields, full[:8], width=12),
        "fused_eight": fused[:8],
        "protected_two_eight": merge_menu(original[:2], fused, width=8),
        "diverse_eight": diverse_completion(original[:2], fused, 8),
        "fused_twelve": fused[:12],
        "protected_eight_twelve": merge_menu(original, fused, width=12),
        "diverse_twelve": diverse_completion(original, fused, 12),
    }


def record_measure(counter, menu, reference, expected):
    counter["records"] += 1
    counter["offers"] += len(menu)
    if expected:
        present = expected in menu
        original = expected in reference
        family = expected.rpartition("/")[0]
        counter.update({"eligible": 1, "exact_offered": present, "first_choice": bool(menu) and menu[0] == expected,
                        "family_offered": any(path.rpartition("/")[0] == family for path in menu),
                        "gains": present and not original, "losses": original and not present})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=20)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.retrieval import ProductSearch
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(CATALOG)
    lexical = ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    panels = {key: {row["id"] for row in normalized_rows(data)} for key, data in config["cohorts"].items()}
    rows = list(normalized_rows(config["panel"]))
    baseline = {row["id"]: row["menus"] for row in normalized_rows(config["menus"])}
    if {row["id"] for row in rows} != baseline.keys() or any(not ids <= baseline.keys() for ids in panels.values()):
        raise ValueError("Product and candidate datasets have different identities")
    totals = defaultdict(lambda: defaultdict(Counter))
    examples = []
    valid_leaves = set(catalog.leaves)
    started_comparison = monotonic()
    count = 0

    def results():
        nonlocal count
        for row in rows:
            if monotonic() >= stop:
                break
            identity, expected = row["id"], row["expected"]
            menus = candidate_menus(row, baseline[identity], lexical, roles, product_fields)
            reference = menus["reference_eight"]
            if any(len(menu) != len(set(menu)) or set(menu) - valid_leaves for menu in menus.values()):
                raise ValueError("Retrieved candidates are repeated or absent from the catalog")
            for name, menu in menus.items():
                for group in ("all", f"source::{row['source']}", *(key for key, ids in panels.items() if identity in ids)):
                    record_measure(totals[group][name], menu, reference, expected)
            if expected and expected not in reference and len(examples) < 20:
                gains = [name for name, menu in menus.items() if expected in menu]
                if gains:
                    examples.append({"id": identity, "source": row["source"], "expected": expected,
                                     "old_menu": reference, "policies_recovering_label": gains})
            count += 1
            if count % 150 == 0:
                update_current(phase=f"Compared candidate lists for {count:,} supplier groups",
                               hill_metrics={"retrieval comparison groups": count}, device="cpu")
            yield {"id": identity, "menus": menus}

    archive = persist(FOLDER / f"{config['id']}-menus.jsonl.gz", results())
    seconds = monotonic() - started_comparison
    if count != len(rows):
        raise TimeoutError(f"The complete native comparison requires {len(rows)} groups. Saved {count}.")
    receipt = FOLDER / f"{config['id']}.json"
    write_json(receipt, {"records": count, "menus": archive, "metrics": totals, "examples": examples,
                         "seconds": seconds, "groups_per_minute": 60 * count / seconds})
    update_current(phase=f"Verified candidate availability for {count:,} supplier groups",
                   hill_metrics={name: stats["exact_offered"] for name, stats in totals["all"].items()},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)}, device="cpu")


if __name__ == "__main__":
    main()
