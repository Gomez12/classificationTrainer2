"""Measure whether compound matching recovers missing catalog candidates on supplier data."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current


def merge_menu(*menus, width=8):
    return list(dict.fromkeys(leaf for menu in menus for leaf in menu))[:width]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    entry = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(entry, config, progress, reserve=30)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.retrieval import ProductSearch

    frozen = {record["id"]: record["menus"] for record in normalized_rows(config["menus"])}
    source = list(normalized_rows(config["panel"]))
    if set(frozen) != {row["id"] for row in source}:
        raise ValueError("Candidate references do not match the provisional supplier products")
    groups = defaultdict(list)
    for row in source:
        groups[row["source"]].append(row)
    # Interleave sources so the run stays broad if the session envelope interrupts it.
    panel = [group[index] for index in range(max(map(len, groups.values())))
             for group in groups.values() if index < len(group)]
    update_current(phase=f"Building compound and spelling candidate index for {len(panel):,} supplier cases")
    search = ProductSearch(Catalog(CATALOG))
    measurements = defaultdict(Counter)
    by_source = defaultdict(lambda: defaultdict(Counter))
    errors = Counter()
    examples = []
    count = 0
    started = last = monotonic()
    for row in panel:
        if monotonic() >= stop:
            break
        old = frozen[row["id"]]["first_four_preserved"]
        fields = frozen[row["id"]]["sale_field_weights"]
        fuzzy = [leaf for leaf, _ in search.retrieve(row["evidence"], 8, row["language"])]
        menus = {"original": old, "product_fields_only": fields, "compound_match": fuzzy,
                 "preserved_four_plus_compound": merge_menu(old[:4], fuzzy, old),
                 "product_fields_plus_compound": merge_menu(fields[:4], fuzzy, old)}
        widths = dict.fromkeys(menus, 8)
        for width in config.get("additional_widths", []):
            name = f"preserve_original_then_complement_{width}"
            widths[name] = width
            menus[name] = merge_menu(old, fields, fuzzy, width=width)
        expected = row["expected"]
        for name, menu in menus.items():
            for stats in (measurements[name], by_source[row["source"]][name]):
                stats["records"] += 1
                stats["full_menu"] += len(menu) == widths[name]
                if not expected:
                    continue
                found, offered = expected in menu, expected in old
                stats["eligible"] += 1
                stats["exact_at_1"] += bool(menu and expected == menu[0])
                stats[f"exact_at_{widths[name]}"] += found
                stats["gains"] += found and not offered
                stats["losses"] += offered and not found
        if expected and expected not in old and expected in menus["product_fields_plus_compound"] and len(examples) < 14:
            examples.append({"id": row["id"], "source": row["source"], "expected": expected,
                             "original": old, "product_fields_plus_compound": menus["product_fields_plus_compound"]})
        errors["no_original_menu"] += not bool(old)
        count += 1
        if monotonic() - last >= 15:
            last = monotonic()
            update_current(phase=f"Compared native candidate availability for {count:,} supplier groups",
                           hill_metrics={"supplier groups compared": count}, device="cpu")
    report = {"pairs": count, "target": len(panel), "metrics": measurements, "by_source": by_source,
              "examples": examples, "issues": errors, "seconds": monotonic() - started,
              "scope": "Exploratory retrieval on provisional supplier references"}
    receipt = FOLDER / f"{config['id']}.json"
    write_json(receipt, report)
    update_current(phase=f"Saved real-source candidate tradeoffs on {count:,} groups",
                   hill_metrics={f"{name} · exact offered": sum(value for key, value in stats.items()
                                                               if key.startswith("exact_at_") and key != "exact_at_1")
                                 for name, stats in measurements.items()},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)}, device="cpu")


if __name__ == "__main__":
    main()
