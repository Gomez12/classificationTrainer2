"""Measure catalogue retrieval after excluding localized brand field names from query terms."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic
from unittest.mock import patch

from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import candidate_menus, record_measure
from hill_panels import menu_views
from teacher import FOLDER, PROGRESS, RELEASE, update_current


BRAND_FIELDS = {"brand", "merk", "marque", "marke"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=20)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime import retrieval
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    index, lexical = WeightedIndex(catalog, terms), retrieval.ProductSearch(catalog)
    role = RoleRetrieval(catalog, lexical, "role_chars")
    valid = set(catalog.leaves)
    fields = retrieval.FIELD_NAMES | BRAND_FIELDS
    reports = {}
    distinct_groups = defaultdict(set)
    started_pairs = monotonic()

    def menu(row):
        views = menu_views(index, row, terms, retrieval.evidence_terms)
        return candidate_menus(row, views, lexical, role, product_fields)["fused_eight"]

    def comparisons():
        for cohort, descriptor in config["panels"].items():
            original_counts, corrected_counts, changed = Counter(), Counter(), Counter()
            reports[cohort] = {"baseline": original_counts, "corrected": corrected_counts, "changes": changed}
            for row in normalized_rows(descriptor):
                if monotonic() >= stop:
                    raise TimeoutError(f"The replay budget ended during {cohort}")
                expected = row["expected"]
                if expected and expected not in valid:
                    changed["reference outside current catalog"] += 1
                    continue
                if "language" not in row:
                    row = {**row, "language": "und"}
                original = menu(row)
                with patch.object(retrieval, "FIELD_NAMES", fields):
                    corrected = menu(row)
                if any(len(options) != len(set(options)) or set(options) - valid for options in (original, corrected)):
                    raise ValueError("The comparison includes invalid catalog options")
                if "group" in row:
                    distinct_groups[cohort].add(row["group"])
                else:
                    distinct_groups[cohort].add(row["source_group_sha256"])
                record_measure(original_counts, original, original, expected)
                record_measure(corrected_counts, corrected, original, expected)
                changed["selections changed"] += original != corrected
                changed["top option changed"] += original[:1] != corrected[:1]
                changed["diagnostic option before"] += config["diagnostic_path"] in original
                changed["diagnostic option after"] += config["diagnostic_path"] in corrected
                yield {"cohort": cohort, **row, "menu": original, "candidate_menu": corrected}

    path = FOLDER / f"{config['id']}.json"
    archive = persist(FOLDER / f"{config['id']}-paired-menus.jsonl.gz", comparisons())
    if not archive["records"]:
        raise TimeoutError("No matched menu comparisons completed")
    paired_seconds = monotonic() - started_pairs
    write_json(path, {"catalog": catalog.version, "panels": reports, "pairs": archive,
                      "distinct_groups": {key: len(groups) for key, groups in distinct_groups.items()},
                      "pairs_per_minute": 60 * archive["records"] / paired_seconds,
                      "seconds": monotonic() - started})
    update_current(phase=f"Compared {archive['records']:,} matched catalog menus without brand headings",
                   hill_metrics={key: value["changes"]["selections changed"] for key, value in reports.items()},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
