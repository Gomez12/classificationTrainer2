"""Measure exact supplier outcomes and known incompatible title choices separately."""

import argparse
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_caption_replay import score_cohort
from hill_catalog_corroborated_title import CorroboratedTitle
from hill_catalog_coverage_inventory import source_rows
from hill_model import assert_inputs
from teacher import FOLDER, RELEASE, TASK, update_current


def unsupported_outcomes(descriptor, matcher, catalog, literal):
    references = {row["id"]: row for row in normalized_rows(descriptor["evidence"])}
    traces = [row for trace in descriptor["traces"] for row in source_rows(trace)]
    if len(traces) != len(references) or {row["id"] for row in traces} != references.keys():
        raise ValueError("The incompatible-title labels do not match the recorded inputs")
    replay = score_cohort(descriptor, matcher, catalog, literal, full_assortment=True, require_first_choice=True)
    changes = {row["id"]: row["challenger"] for row in replay["changes"]}
    cases = []
    for row in traces:
        evidence = references[row["id"]]
        forbidden = evidence["unsupported_path"]
        if row["expected"] is not None or forbidden not in catalog.leaves:
            raise ValueError("A known-incompatible title case has an invalid reference")
        cases.append({"id": row["id"], "unsupported_path": forbidden, "reason": evidence["label_evidence"],
                      "reference": row["prediction"], "challenger": changes.get(row["id"], row["prediction"])})
    return {"records": len(cases), "reference_unsupported": sum(row["reference"] == row["unsupported_path"] for row in cases),
            "candidate_unsupported": sum(row["challenger"] == row["unsupported_path"] for row in cases),
            "introduced": sum(row["reference"] != row["unsupported_path"] and row["challenger"] == row["unsupported_path"]
                              for row in cases), "examples": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path[:0] = [str(TASK / "deliverables"), str(RELEASE)]
    from agenttrained.runtime.catalog_evidence import CaptionAgreement, literal
    from runtime.catalog import Catalog
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS

    catalog = Catalog(ROOT / config["current_catalog"])
    matcher = CorroboratedTitle(CaptionAgreement(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS))
    exact = score_cohort(config["cohorts"]["verified_articles"], matcher, catalog, literal,
                         full_assortment=True, require_first_choice=True)
    incompatible = unsupported_outcomes(config["incompatible_titles"], matcher, catalog, literal)
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"catalog": catalog.version, "panels": {"verified_articles": exact},
                     "incompatible_title_diagnostics": incompatible, "seconds": monotonic() - started})
    count = exact["baseline"]["records"] + incompatible["records"]
    update_current(phase=f"Compared corroborated titles on {count} matched real supplier inputs",
                   scores={"Reviewed exact supplier articles": {"baseline": exact["baseline"],
                                                                "challenger": exact["challenger"]}},
                   hill_metrics={k: v for k, v in incompatible.items() if k != "examples"},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
