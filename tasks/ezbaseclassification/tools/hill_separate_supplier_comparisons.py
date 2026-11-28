"""Remove separately identified comparisons from verified sold-item inputs."""

import argparse
from collections import Counter
from pathlib import Path
import re
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_explicit_supplier_role_options import CatalogRoles, DETAILS, REVIEW_ACTIONS, SUPPLIED, TITLES
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


SEPARATE_COMPARISON = re.compile(
    r"^(?:ter vergelijking, apart besteld|separate reference variant|referenz, getrennt bestellt|"
    r"référence commandée séparément)\s*:", re.IGNORECASE
)
SUPPLIED_RAW = re.compile(SUPPLIED.pattern, re.IGNORECASE)


def project(evidence, role, roles):
    if not role.path:
        return evidence
    fields = evidence.split(" | ")
    titles, details = [], []
    for index, field in enumerate(fields):
        key, separator, value = field.partition(": ")
        if not separator or not value:
            continue
        if literal(key) in TITLES:
            titles.append(index)
        elif literal(key) in DETAILS:
            details.append((index, value))
    if len(titles) != 1 or len(details) != 1:
        return evidence
    detail_position, value = details[0]
    if role.action == "explicit supplied variant":
        comparison = SEPARATE_COMPARISON.match(value)
        supplied = SUPPLIED_RAW.search(value)
        if not comparison or not supplied or supplied.start() <= comparison.end():
            return evidence
        item = value[supplied.end():].strip()
        if roles.leaf(item) != role.path:
            return evidence
        fields[titles[0]] = f"Name: {item.removesuffix('.')}"
    elif role.action != "named item with separate reference":
        return evidence
    del fields[detail_position]
    return " | ".join(fields)


def prepare(panel, roles, slug):
    summary = Counter()
    rows = []
    for row in normalized_rows(panel):
        role = roles.inspect(row["evidence"])
        projected = project(row["evidence"], role, roles)
        changed = projected != row["evidence"]
        review = role.action in REVIEW_ACTIONS
        summary.update({"records": 1, "changed evidence": changed,
                        "changed eligible evidence": changed and bool(row["expected"]),
                        "changed review evidence": changed and not row["expected"],
                        "review controls identified": review and not row["expected"],
                        "eligible reviews triggered": review and bool(row["expected"])})
        rows.append({**row, "candidate_menu": row["menu"], "challenger_evidence": projected,
                     "explicit_role_reason": role.action, "role_review_veto": review})
    path = FOLDER / f"{slug}.jsonl.gz"
    return {"panel": persist(path, rows), "input": panel, "metrics": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    roles = CatalogRoles(catalog)
    panels = {name: prepare(panel, roles, f"{config['id']}-{name}") for name, panel in config["panels"].items()}
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"catalog": catalog.version, "panels": panels, "training_eligible": False,
                      "seconds": monotonic() - started})
    update_current(phase="Prepared exact sold-item text with separate comparisons omitted",
                   hill_metrics={key: doc["metrics"]["changed evidence"] for key, doc in panels.items()},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
