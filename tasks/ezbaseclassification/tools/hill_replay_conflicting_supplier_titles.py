"""Replay supplied-title and material review checks over exact matching model traces."""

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
from hill_hierarchy_material_conflict_replay import title_material_conflict
from hill_model import assert_inputs
from hill_physical_variant_panels import FORMAT
from hill_project_repeated_group_title import projection
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import AssortmentFields
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


def different_supplied_titles(evidence, menu, matcher, catalog, locale):
    chunks = evidence.split(" | ")
    candidates = []
    groups = set()
    for position, chunk in enumerate(chunks):
        field, separator, value = chunk.partition(": ")
        if not separator or not value:
            continue
        key = literal(field)
        if key in matcher.names:
            candidates.append((position, literal(value)))
        if matcher.levels.get(key, (-1,))[0] == 2:
            groups.add(literal(value))
    if (locale not in catalog.languages or len(candidates) != 2 or candidates[0][1] == candidates[1][1]
            or len(groups) != 1 or any(label in groups for _, label in candidates)):
        return False
    paths = []
    for (_, label), (other_position, _) in zip(candidates, reversed(candidates), strict=True):
        evidence_without_other_title = " | ".join(
            chunk for index, chunk in enumerate(chunks) if index != other_position)
        path = matcher.match(evidence_without_other_title)
        if path not in menu or literal(catalog.labels(path, locale)[-1] or "") != label:
            return False
        paths.append(path)
    return paths[0] != paths[1] and paths[0].rpartition("/")[0] == paths[1].rpartition("/")[0]


def material_conflict(evidence, menu, matcher, catalog, locale):
    if locale not in FORMAT:
        return False
    text, supported = projection(evidence, menu, matcher)
    supported = supported or matcher.match(text)
    if supported not in menu:
        return False
    parts = []
    for chunk in text.split(" | "):
        field, separator, value = chunk.partition(": ")
        if separator and literal(field) in matcher.names:
            field = FORMAT[locale][0]
        parts.append(field + separator + value)
    return bool(title_material_conflict({"language": locale, "qualified_hierarchy": supported,
                                         "evidence": " | ".join(parts), "menu": menu}, catalog))


def reason(case, matcher, catalog):
    args = (case["evidence"], case["menu"], matcher, catalog, case["language"])
    if different_supplied_titles(*args):
        return "two distinct corroborated supplied titles"
    if material_conflict(*args):
        return "corroborated sold title conflicts with supplied material"
    return None


def compare(descriptor, matcher, catalog):
    cases = {row["id"]: row for row in normalized_rows(descriptor["panel"])}
    changes, originals, after = [], [], []
    for score in source_rows(descriptor["trace"]):
        case = cases.pop(score["id"])
        if any(case[key] != score[key] for key in ("group", "expected", "format", "language", "menu")):
            raise ValueError("The source review replay needs exact frozen model evidence")
        activation = reason(case, matcher, catalog)
        output = {**score, "prediction": None, "guarded_review": activation} if activation else score
        originals.append(score)
        after.append(output)
        if activation:
            changes.append({"id": score["id"], "expected": score["expected"], "previous": score["prediction"],
                            "reason": activation, "evidence": case["evidence"]})
    if cases:
        raise ValueError("The frozen source panel is missing model outcomes")
    return {"baseline": summarize(originals), "challenger": summarize(after),
            "paired": paired_measures(zip(originals, after, strict=True)), "examples": changes,
            "activation_counts": Counter(row["reason"] for row in changes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS

    catalog = Catalog(ROOT / config["current_catalog"])
    matcher = AssortmentFields(catalog, TITLE_FIELDS | {"nom", "dénomination", "artikelbezeichnung", "product"},
                               DESCRIPTION_FIELDS)
    cohorts = {key: compare(data, matcher, catalog) for key, data in config["cohorts"].items()}
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"catalog": catalog.version, "cohorts": cohorts, "new_model_forwards": 0,
                      "seconds": monotonic() - started})
    update_current(phase="Checked exact conflicting source fields against matched original model decisions",
                   hill_metrics={f"{key} · appropriate reviews": data["challenger"]["reviewed"]
                                 for key, data in cohorts.items()},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
