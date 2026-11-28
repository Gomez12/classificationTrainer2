"""Adopt a second model choice only when the named path is independently corroborated."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

from baseline import summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_evaluate import paired_measures
from hill_model import assert_inputs
from hill_project_repeated_group_title import projection
from hill_replay_conflicting_supplier_titles import reason
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import AssortmentFields
from teacher import FOLDER, RELEASE, update_current


def compare(config, matcher, catalog):
    cases = {row["id"]: row for row in normalized_rows(config["panel"])}
    references, alternatives, retained, changes = [], [], [], []
    status = Counter()
    for item in source_rows(config["paired_trace"]):
        left, right = item["reference"], item["candidate"]
        case = cases.pop(left["id"])
        if (item["evidence"] != case["evidence"] or any(
                any(score[k] != case[k] for k in ("id", "expected", "group", "menu", "language"))
                for score in (left, right))):
            raise ValueError("A comparison score does not match the original prepared evidence")
        projected, verified = projection(case["evidence"], case["menu"], matcher)
        verified = verified or matcher.match(projected)
        status["corroborated"] += verified in case["menu"]
        use_named = (verified in case["menu"] and left["prediction"] != verified and
                     right["prediction"] == verified and not reason(case, matcher, catalog))
        if use_named:
            changes.append({"id": case["id"], "group": case["group"], "expected": case["expected"],
                            "before": left["prediction"], "after": right["prediction"], "evidence": case["evidence"]})
        references.append(left)
        alternatives.append(right)
        retained.append(right if use_named else left)
    if cases:
        raise ValueError("The selected evidence panel lacks matched decisions")
    return {"baseline": summarize(references), "unguarded_labels": summarize(alternatives),
            "guarded_labels": summarize(retained), "paired": paired_measures(zip(references, retained, strict=True)),
            "proof": status, "changes": changes}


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
    matcher = AssortmentFields(catalog, TITLE_FIELDS | {"artikelname", "nom", "dénomination",
                                                       "artikelbezeichnung", "product name", "product"},
                               DESCRIPTION_FIELDS)
    cohorts = {name: compare(data, matcher, catalog) for name, data in config["cohorts"].items()}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"catalog": catalog.version, "cohorts": cohorts, "new_model_forwards": 0,
                        "seconds": monotonic() - started})
    update_current(phase="Replayed corroborated secondary choices against the original result",
                   hill_metrics={key: item["guarded_labels"]["correct"] for key, item in cohorts.items()},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
