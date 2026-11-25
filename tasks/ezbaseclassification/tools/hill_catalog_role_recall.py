"""Compare explicit role-aware search across every current catalog leaf."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows, query_weights, WeightedIndex
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import record_measure
from hill_native_retrieval import merge_menu
from teacher import FOLDER, PROGRESS, RELEASE, TASK, update_current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=35)
    sys.path[:0] = [str(TASK / "deliverables"), str(RELEASE)]
    from agenttrained.runtime.catalog_evidence import literal
    from agenttrained.runtime.supplied_fields import sold_item_projection
    from runtime.catalog import Catalog, terms
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
    from runtime.retrieval import evidence_terms

    catalog = Catalog(ROOT / config["current_catalog"])
    valid = set(catalog.leaves)
    titles, descriptions = ({literal(key) for key in source} for source in (TITLE_FIELDS, DESCRIPTION_FIELDS))
    index = WeightedIndex(catalog, terms)
    total = 0
    last = started

    def menu(evidence, language):
        _, plain = index.retrieve(evidence_terms(evidence), language)
        weighted = index.weighted(query_weights(evidence, terms), language)
        return merge_menu(plain[:4], weighted, plain)

    reports = {}
    for name, panel in config["cohorts"].items():
        lexical = {row["id"]: row["menus"]["fused_eight"] for row in normalized_rows(panel["menus"])} if "menus" in panel else None
        examples = defaultdict(list)
        metrics = defaultdict(lambda: defaultdict(Counter))
        pass_ids = defaultdict(set)
        counts = Counter()
        groups = set()

        def results():
            nonlocal total, last
            for row in normalized_rows(panel["panel"]):
                if monotonic() >= stop:
                    raise TimeoutError("The complete all-leaf role comparison exceeded its bound")
                original = row["evidence"]
                cleaned, projected, reason, excluded = sold_item_projection(original, titles, descriptions)
                language = row["language"]
                base = menu(original, language) if lexical is None else lexical.pop(row["id"])
                base = [leaf for leaf in base if leaf in valid]
                clean = menu(cleaned, language) if cleaned != original else base
                replacement = menu(projected, language) if projected != original else base
                append = merge_menu(base, replacement, width=10)
                arms = {"reference": base, "cleaned": clean, "sold_projection": replacement, "protected_append": append}
                expected = row["expected"]
                counts.update([reason, "processed"])
                groups.add(row["group"])
                for key, options in arms.items():
                    if len(set(options)) != len(options) or set(options) - valid:
                        raise ValueError("Role steering produced an invalid catalog candidate")
                    layout = row.get("layout", row["format"])
                    for section in ("all", f"layout::{layout}", f"locale::{row['fixture_language']}", f"role::{reason}"):
                        record_measure(metrics[section][key], options, base, expected)
                    if expected and expected in options:
                        pass_ids[key].add(expected)
                if expected and ((expected in base) != (expected in replacement)):
                    status = "gained" if expected in replacement else "lost"
                    if len(examples[status]) < 16:
                        examples[status].append({"id": row["id"], "expected": expected, "caption": catalog.nodes[expected]["nl-NL"],
                                                 "removed": excluded, "old": original[:420], "new": projected[:420],
                                                 "menus": arms})
                total += 1
                if monotonic() - last >= 30:
                    last = monotonic()
                    update_current(phase=f"Measured explicit role effects on {total:,} paired examples",
                                   hill_metrics={"paired products": total, "cohort": name}, device="cpu")
                yield {"id": row["id"], "group": row["group"], "expected": expected, "role_transform": reason,
                       "projected_evidence": projected if projected != original else None, "menus": arms}

        trace = persist(FOLDER / f"{config['id']}-{name}-menus.jsonl.gz", results())
        if lexical:
            raise ValueError("Some supplier rows were not evaluated against their frozen menu")
        reports[name] = {"metrics": metrics, "distinct": {arm: len(paths) for arm, paths in pass_ids.items()},
                         "groups": len(groups), "counts": counts, "examples": examples, "trace": trace}
    output = FOLDER / f"{config['id']}.json"
    report = {"catalog": catalog.version, "paired": total, "panels": reports, "seconds": monotonic() - started}
    write_json(output, report)
    update_current(phase=f"Verified role-aware shortlists on {total:,} matched records",
                   hill_metrics={k: p["distinct"] for k, p in reports.items()},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
