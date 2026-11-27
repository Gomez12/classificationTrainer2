"""Replay explicit connection-order evidence against frozen classifier decisions."""

import argparse
from collections import Counter
from pathlib import Path
import re
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_catalog_inch_variant import outcome
from hill_model import assert_inputs, bounded_stop
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import AssortmentFields
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.supplied_fields import sold_item_projection
from teacher import FOLDER, PROGRESS, RELEASE, TASK, update_current


def reordered_connections(reference, supplied):
    """Recognize a single adjacent swap within an otherwise identical three-way caption."""
    left = re.split(r"\s+(?:x|×)\s+", reference)
    right = re.split(r"\s+(?:x|×)\s+", supplied)
    if len(left) != 3 or len(right) != 3 or left == right:
        return False
    first_left, first_right = left[0].rsplit(maxsplit=1), right[0].rsplit(maxsplit=1)
    last_left, last_right = left[2].split(maxsplit=1), right[2].split(maxsplit=1)
    if (any(len(parts) != 2 for parts in (first_left, first_right, last_left, last_right))
            or first_left[0] != first_right[0] or last_left[1] != last_right[1]):
        return False
    # Commas delimit the connection specification in some catalog captions.
    if last_left[0].endswith(",") != last_right[0].endswith(","):
        return False
    old = (first_left[1], left[1], last_left[0].removesuffix(","))
    new = (first_right[1], right[1], last_right[0].removesuffix(","))
    return new in ((old[1], old[0], old[2]), (old[0], old[2], old[1]))


def refine(issued, menu, evidence, assortment, catalog):
    if issued is None or not re.search(r"\s(?:x|×)\s", evidence, re.IGNORECASE):
        return issued
    _, projected, role, excluded = sold_item_projection(evidence, assortment.names, assortment.descriptions)
    if role != "explicit supplied and excluded roles":
        return issued
    reference = literal(excluded.partition(": ")[2].strip().removesuffix("."))
    supplied = literal(projected.split(" | ", 1)[0].removeprefix("Name: "))
    if not reordered_connections(reference, supplied):
        return issued
    supported = assortment.match(evidence)
    if (supported is None or supported == issued or supported not in menu
            or supported.rpartition("/")[0] != issued.rpartition("/")[0]):
        return issued
    if any(literal(catalog.labels(issued, locale)[-1]) == reference
           and literal(catalog.labels(supported, locale)[-1]) == supplied for locale in catalog.languages):
        return supported
    return issued


def replay(sources, development_families, assortment, catalog, stop):
    plans, panels, seen = {}, {}, set()
    for cohort, traces in sources.items():
        for source in traces:
            if monotonic() >= stop:
                raise TimeoutError("The complete frozen comparison exceeded its bound")
            plan = source["plan"]
            if plan["sha256"] not in plans:
                plans[plan["sha256"]] = list(normalized_rows(plan))
            evidence = plans[plan["sha256"]]
            for row in source_rows(source["trace"]):
                case = evidence[row["case_index"]]
                if row["id"] in seen or any(case[key] != row[key] for key in
                                           ("id", "group", "expected", "menu", "language", "format")):
                    raise ValueError("A connection-order decision differs from its frozen evidence")
                seen.add(row["id"])
                panel = "development" if row["group"] in development_families else cohort
                counts = panels.setdefault(panel, {"records": 0, "families": set(), "baseline": Counter(),
                                                   "challenger": Counter(), "changes": []})
                original = case.get("original_evidence", case["evidence"])
                candidate = refine(row["prediction"], row["menu"], original, assortment, catalog)
                counts["records"] += 1
                counts["families"].add(row["group"])
                counts["baseline"][outcome(row["prediction"], row["expected"])] += 1
                counts["challenger"][outcome(candidate, row["expected"])] += 1
                if candidate != row["prediction"]:
                    counts["changes"].append({"id": row["id"], "expected": row["expected"],
                                              "reference": row["prediction"], "challenger": candidate,
                                              "group": row["group"], "evidence": original})
    return {name: {**values, "families": len(values["families"])} for name, values in panels.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=12)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS

    catalog = Catalog(ROOT / config["current_catalog"])
    assortment = AssortmentFields(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    panels = replay(config["cohorts"], set(config["development_families"]), assortment, catalog, stop)
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"catalog": catalog.version, "panels": panels, "seconds": monotonic() - started})
    total = sum(panel["records"] for panel in panels.values())
    update_current(phase=f"Compared connection-order evidence on {total:,} matched archived inputs",
                   hill_metrics={name: len(panel["changes"]) for name, panel in panels.items()},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
