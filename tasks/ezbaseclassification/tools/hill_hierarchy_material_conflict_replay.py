"""Check explicit sold material against a corroborated title and offered siblings."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_qualified_review_replay import summarize
from hill_evaluate import paired_measures
from hill_material_context import PATTERNS, fields, material_choices, material_value
from hill_model import assert_inputs
from hill_reviewed_material_panels import independent_materials
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


def title_material_conflict(case, catalog):
    locale = case["language"]
    supported = case["qualified_hierarchy"]
    if locale not in PATTERNS or supported not in case["menu"]:
        return None
    _, names, values, _, _ = fields(case["evidence"], locale)
    if len(names) != 1 or not values:
        return None
    caption = catalog.labels(supported, locale)[-1]
    if not caption or literal(names[0][1]) != literal(caption):
        return None
    match = PATTERNS[locale].search(caption)
    if match is None:
        return None
    stem = caption[:match.start()].rstrip(", ")
    offered = material_choices(case["menu"], catalog, locale, stem)
    family = supported.rpartition("/")[0]
    choices = offered.get(family, {})
    title_material = material_value(match[1], locale)
    other_materials = {material_value(value, locale) for _, value in values}
    conflicts = sorted(mat for mat in other_materials & choices.keys() if independent_materials(title_material, mat))
    if title_material not in choices or not conflicts:
        return None
    return {"title_material": title_material, "conflicting_fields": conflicts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    cases = list(normalized_rows(config["panel"]))
    if len(cases) != len({case["id"] for case in cases}):
        raise ValueError("The material review test repeats fixture IDs")
    pairs, reviews, by_scope = [], [], defaultdict(list)
    for case in cases:
        conflict = title_material_conflict(case, catalog)
        output = {**case, "prediction": None} if conflict else case
        pairs.append((case, output))
        by_scope[case["scope"]].append((case, output))
        if conflict:
            reviews.append({"id": case["id"], "group": case["group"], "language": case["language"],
                            "reference": case["prediction"], "evidence": case["evidence"],
                            "expected": case["expected"], **conflict})

    def metrics(rows):
        return {"baseline": summarize(a for a, _ in rows), "challenger": summarize(b for _, b in rows),
                "paired": paired_measures(rows)}

    output = FOLDER / f"{config['id']}.json"
    report = {"catalog": catalog.version, **metrics(pairs), "groups": len({case["group"] for case in cases}),
              "by_scope": {key: metrics(rows) for key, rows in by_scope.items()}, "detected_conflicts": reviews,
              "new_model_forwards": 0, "seconds": monotonic() - started}
    write_json(output, report)
    update_current(phase=f"Replayed explicit sold title and material checks on {len(cases)} protected outcomes",
                   hill_metrics={"matched cases": len(cases), "verified conflicts": len(reviews)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
