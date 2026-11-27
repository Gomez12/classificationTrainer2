"""Compare identical-caption decisions against corroborating assortment fields."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from time import monotonic

from baseline import summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import paired_measures
from hill_model import assert_inputs
from teacher import FOLDER, RELEASE, TASK, update_current


def apply_assortment(row, evidence, assortment, catalog, literal):
    issued = row["prediction"]
    if issued is None:
        return issued
    locale = row.get("choice_locale", row["language"])
    tag = catalog.language("nl-NL" if locale == "und" else locale, issued)
    caption = literal(catalog.nodes[issued][tag])
    equivalent = [leaf for leaf in row["menu"] if leaf != issued
                  and literal(catalog.nodes[leaf].get(tag, "")) == caption]
    if not equivalent:
        return issued
    supported = assortment.match(evidence)
    return supported if supported in equivalent else issued


def score_cohort(descriptor, assortment, catalog, literal, *, full_assortment=False, require_first_choice=False):
    evidence = {row["id"]: row for row in normalized_rows(descriptor["evidence"])}
    before, after, changes = [], [], []
    valid = set(catalog.leaves)
    measured = set()
    for trace in descriptor["traces"]:
        path = ROOT / trace["path"]
        if digest(path) != trace["sha256"]:
            raise ValueError("The catalog decision trace changed")
        count = 0
        with path.open(encoding="utf-8") as source:
            for record in map(json.loads, source):
                row = record[trace["arm"]] if "arm" in trace else record
                case = evidence[row["id"]]
                if row["id"] in measured or any(case[key] != row[key] for key in ("group", "expected", "language", "format")):
                    raise ValueError("The trace does not match its frozen product evidence")
                if set(row["menu"]) - valid or (row["prediction"] and row["prediction"] not in row["menu"]):
                    raise ValueError("The trace contains an invalid catalog path")
                measured.add(row["id"])
                count += 1
                if full_assortment:
                    evidence_text = case.get("original_evidence", case["evidence"])
                    supported = assortment.match(evidence_text)
                    if require_first_choice and supported not in row["menu"][:1]:
                        supported = None
                    prediction = supported or row["prediction"]
                else:
                    prediction = apply_assortment(row, case["evidence"], assortment, catalog, literal)
                if prediction is not None and prediction not in valid:
                    raise ValueError("A corroborated assortment resolved outside the current catalog")
                before.append(row)
                after.append({**row, "prediction": prediction})
                if prediction != row["prediction"]:
                    changes.append({"id": row["id"], "expected": row["expected"], "reference": row["prediction"],
                                    "challenger": prediction, "format": row["format"]})
        if count != trace["records"]:
            raise ValueError("The trace has an unexpected number of archived predictions")
    return {"baseline": summarize(before), "challenger": summarize(after),
            "groups": len({row["group"] for row in before}),
            "paired": paired_measures(zip(before, after, strict=True)), "changes": changes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path[:0] = [str(TASK / "deliverables"), str(RELEASE)]
    from agenttrained.runtime.assortment_fields import AssortmentFields
    from agenttrained.runtime.catalog_evidence import literal
    from runtime.catalog import Catalog
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS

    catalog = Catalog(ROOT / config["current_catalog"])
    assortment = AssortmentFields(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    corroborated_title = config.get("corroborated_title", False)
    if config.get("section_group_assortment"):
        from hill_catalog_section_group import SectionGroupAssortment

        assortment = SectionGroupAssortment(catalog, assortment)
    elif corroborated_title:
        from agenttrained.runtime.catalog_evidence import CaptionAgreement
        from hill_catalog_corroborated_title import CorroboratedTitle

        assortment = CorroboratedTitle(CaptionAgreement(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS))
    panels = {name: score_cohort(descriptor, assortment, catalog, literal,
                                full_assortment=corroborated_title or config.get("full_assortment", False),
                                require_first_choice=corroborated_title)
              for name, descriptor in config["cohorts"].items()}
    path = FOLDER / f"{config['id']}.json"
    pairs = sum(panel["baseline"]["records"] for panel in panels.values())
    write_json(path, {"catalog": catalog.version, "records": pairs, "panels": panels, "seconds": monotonic() - started})
    if corroborated_title:
        comparison = "corroborated exact title"
    else:
        comparison = "fully corroborated assortment" if config.get("full_assortment") else "identical-caption"
    update_current(phase=f"Checked {comparison} decisions on {pairs:,} matched archived cases",
                   scores={name: {"baseline": panel["baseline"], "challenger": panel["challenger"]}
                           for name, panel in panels.items()},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
