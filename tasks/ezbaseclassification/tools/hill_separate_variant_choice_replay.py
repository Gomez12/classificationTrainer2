"""Require changed separate-variant choices to match the supplied material and family."""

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
from hill_material_context import fields, material_choices, material_value, project_separate_variant
from hill_model import assert_inputs
from hill_reviewed_material_panels import independent_materials
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


def corroborated_options(evidence, menu, catalog, locale):
    if project_separate_variant(evidence, menu, catalog, locale) == evidence:
        return ()
    _, titles, supplied_values, descriptions, label = fields(evidence, locale)
    material = material_value(supplied_values[0][1], locale)
    families = material_choices(menu, catalog, locale, titles[0][1])
    marker = literal(label) + ": "
    alternates = {text.removeprefix(marker).removesuffix(".") for _, value in descriptions
                  if (text := literal(value)).startswith(marker)}
    qualified = [(family, choices[material]) for family, choices in families.items()
                 if material in choices and any(alternates & captions for other, captions in choices.items()
                                                   if independent_materials(material, other))]
    if len(qualified) != 1:
        return ()
    family, allowed = qualified[0]
    return tuple(path for path in menu if path.rpartition("/")[0] == family
                 and (caption := catalog.labels(path, locale)[-1]) and literal(caption) in allowed)


def compare(cohort, catalog, *, retain_corroborated_reference=False):
    cases = {row["id"]: row for row in normalized_rows(cohort["panel"])}
    triples, filtered, retained, seen = [], [], [], set()
    counts = Counter()
    for row in source_rows(cohort["trace"]):
        before, after = row["reference"], row["candidate"]
        key = before["id"]
        case = cases[key]
        if (key in seen or row["evidence"] != case["evidence"] or before["menu"] != case["menu"]
                or after["menu"] != case["menu"] or any(before[field] != case[field] or after[field] != case[field]
                                                         for field in ("group", "expected", "language", "format"))):
            raise ValueError("The recorded material projection belongs to different evidence")
        evidence = project_separate_variant(case["evidence"], case["menu"], catalog, row["choice_locale"])
        if row.get("challenger_evidence", row["evidence"]) != evidence:
            raise ValueError("The recorded score used a different separate-variant projection")
        seen.add(key)
        supported = corroborated_options(case["evidence"], case["menu"], catalog, row["choice_locale"])
        proposed = after["prediction"]
        changed = row.get("challenger_evidence", row["evidence"]) != row["evidence"]
        final = after
        if changed and proposed and proposed != before["prediction"]:
            counts["newly issued projected choice"] += 1
            if len(supported) != 1 or proposed not in supported:
                final = before
                filtered.append({"id": key, "expected": case["expected"], "evidence": case["evidence"],
                                 "prospective_path": proposed, "retained": before["prediction"],
                                 "corroborated_options": supported})
        elif (changed and not proposed and retain_corroborated_reference
              and len(supported) == 1 and supported[0] == before["prediction"]):
            final = before
            retained.append({"id": key, "expected": case["expected"], "evidence": case["evidence"],
                             "retained": before["prediction"], "corroborated_options": supported})
        triples.append((before, after, final))
    if seen != cases.keys():
        raise ValueError("The frozen model comparison is incomplete")
    return {"baseline": summarize(a for a, _, _ in triples), "projection": summarize(b for _, b, _ in triples),
            "guarded_projection": summarize(c for _, _, c in triples),
            "paired_vs_reference": paired_measures((a, c) for a, _, c in triples),
            "filtered": filtered, "retained_corroborated_existing": retained, "counts": counts,
            "groups": len({row["group"] for row in cases.values()})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    retain = config.get("retain_corroborated_reference", False)
    cohorts = {name: compare(value, catalog, retain_corroborated_reference=retain)
               for name, value in config["cohorts"].items()}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"catalog": catalog.version, "cohorts": cohorts, "new_model_forwards": 0,
                        "seconds": monotonic() - started})
    update_current(phase="Compared corroborated choices after projecting separately offered material variants",
                   hill_metrics={name: len(value["filtered"]) for name, value in cohorts.items()},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
