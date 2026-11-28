"""Compare shortlist alternatives built from the verified ABB product title."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import candidate_menus, record_measure
from hill_panels import menu_views
from teacher import FOLDER, PROGRESS, RELEASE, update_current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=25)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    index, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    role = RoleRetrieval(catalog, lexical, "role_chars")
    valid = set(catalog.leaves)
    known = {row["id"]: row["expected"] for row in normalized_rows(config["verified"]) if row["expected"]}
    metrics = {method: Counter() for method in ("full description", "title only", "combined")}
    changes, measured = Counter(), set()

    def rows():
        for row in normalized_rows(config["ungraded"]):
            if monotonic() >= stop:
                raise TimeoutError("The title retrieval comparison did not complete")
            baseline = row["candidate_menu"]
            title, _, _ = product_fields(row["challenger_evidence"])
            focused = {"language": row["language"], "evidence": f"Name: {title}"}
            title_options = (candidate_menus(focused, menu_views(index, focused, terms, evidence_terms),
                                            lexical, role, product_fields)["fused_eight"] if title else baseline)
            together = list(dict.fromkeys(title_options[:4] + baseline + title_options))[:8]
            expected = known.get(row["id"])
            if expected:
                measured.add(row["id"])
            for method, options in zip(metrics, (baseline, title_options, together), strict=True):
                if len(options) != len(set(options)) or set(options) - valid:
                    raise ValueError("The shortlist comparison includes invalid options")
                record_measure(metrics[method], options, baseline, expected)
            changes["title available"] += bool(title)
            changes["title changed first choice"] += title_options[:1] != baseline[:1]
            changes["title menu changed"] += title_options != baseline
            changes["observed article identities"] += 1
            yield {**row, "title_menu": title_options, "combined_menu": together}

    trace = persist(FOLDER / f"{config['id']}-title-option-comparisons.jsonl.gz", rows())
    if trace["records"] != config["ungraded"]["records"] or measured != known.keys():
        raise ValueError("The result must cover all ungraded identities and verified positive references")
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"catalog": catalog.version, "counts": changes, "positive_options": metrics,
                      "trace": trace, "verified_positive_records": len(measured), "seconds": monotonic() - started})
    update_current(phase=f"Measured title-specific options for {trace['records']:,} ABB articles",
                   hill_metrics=dict(changes), provenance={"path": path.relative_to(ROOT).as_posix(),
                                                          "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
