"""Replay a narrowly corroborated nominal-inch refinement on archived decisions."""

import argparse
from collections import Counter
from pathlib import Path
import re
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import AssortmentFields
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


INCH_MARKS = ('"', '”', '″', '′′')
INCH_SUFFIX = re.compile(r'(?:\s+|,\s*)(?:\d+(?:[ -]\d+/\d+)?|\d+/\d+)(?:["”]|′′)')


def refine(issued, menu, evidence, assortment, catalog):
    """Keep every review and only refine an issued generic leaf within its own family."""
    if issued is None or not any(mark in evidence for mark in INCH_MARKS):
        return issued
    supported = assortment.match(evidence)
    if supported is None or supported == issued or supported not in menu:
        return issued
    if supported.rpartition("/")[0] != issued.rpartition("/")[0]:
        return issued
    for locale in catalog.languages:
        generic = literal(catalog.labels(issued, locale)[-1])
        specific = literal(catalog.labels(supported, locale)[-1])
        if (generic and not any(mark in generic for mark in INCH_MARKS) and specific.startswith(generic)
                and INCH_SUFFIX.fullmatch(specific[len(generic):])):
            return supported
    return issued


def outcome(prediction, expected):
    if expected is None:
        return "correct review" if prediction is None else "wrong control issue"
    return "exact" if prediction == expected else "wrong" if prediction is not None else "eligible review"


def replay(sources, families, include_development, assortment, catalog, plans):
    seen, groups = set(), set()
    before, after = Counter(), Counter()
    changes = []
    for source in sources:
        plan = source["plan"]
        if plan["sha256"] not in plans:
            plans[plan["sha256"]] = list(normalized_rows(plan))
        evidence_rows = plans[plan["sha256"]]
        trace = source["trace"]
        rows = list(source_rows(trace))
        if len(rows) != trace.get("records", len(rows)):
            raise ValueError("The nominal-size trace differs from its recorded size")
        for row in rows:
            if (row["group"] in families) != include_development:
                continue
            case = evidence_rows[row["case_index"]]
            if row["id"] in seen or any(case[key] != row[key] for key in
                                       ("id", "group", "expected", "menu", "language", "format")):
                raise ValueError("The nominal-size trace differs from its frozen case plan")
            seen.add(row["id"])
            groups.add(row["group"])
            reference, expected = row["prediction"], row["expected"]
            evidence = case.get("original_evidence", case["evidence"])
            selected = refine(reference, row["menu"], evidence, assortment, catalog)
            before[outcome(reference, expected)] += 1
            after[outcome(selected, expected)] += 1
            if selected != reference:
                changes.append({"id": row["id"], "group": row["group"], "expected": expected,
                                "reference": reference, "candidate": selected, "evidence": evidence})
    return {"records": len(seen), "families": len(groups), "baseline": before, "candidate": after, "changes": changes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS

    catalog = Catalog(ROOT / config["current_catalog"])
    assortment = AssortmentFields(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    families = set(config["development_families"])
    plans = {}
    panels = {name: replay(sources, families, name == "development", assortment, catalog, plans)
              for name, sources in config["cohorts"].items()}
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"catalog": catalog.version, "panels": panels, "seconds": monotonic() - started})
    pairs = sum(panel["records"] for panel in panels.values())
    update_current(phase=f"Compared nominal-inch refinement on {pairs:,} matched archived inputs",
                   hill_metrics={name: len(panel["changes"]) for name, panel in panels.items()},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
