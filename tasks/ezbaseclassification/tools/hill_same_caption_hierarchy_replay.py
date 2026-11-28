"""Replay explicit hierarchy corroboration for same-caption catalog choices."""

import argparse
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_miss_inventory import caption
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import AssortmentFields
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


def qualified_path(evidence, matcher):
    if result := matcher.match(evidence):
        return result
    names, groups = set(), set()
    chunks = evidence.split(" | ")
    for chunk in chunks:
        field, separator, value = chunk.partition(": ")
        key = literal(field)
        if not separator or not value:
            continue
        if key in matcher.names:
            names.add(literal(value))
        if key in matcher.levels and matcher.levels[key][0] == 2:
            groups.add(literal(value))
    if len(names) != 2 or len(groups) != 1 or not groups < names:
        return None
    family = next(iter(groups))
    trimmed = []
    for chunk in chunks:
        field, _, value = chunk.partition(": ")
        if literal(field) in matcher.names and literal(value) == family:
            continue
        trimmed.append(chunk)
    return matcher.match(" | ".join(trimmed))


def same_caption_alternative(case, catalog, matcher):
    prior = case["prediction"]
    if not prior:
        return None
    result = qualified_path(case["evidence"], matcher)
    if not result or result == prior or result not in case["menu"]:
        return None
    locale = case.get("choice_locale") or case["fixture_language"]
    from_label, to_label = (caption(catalog, path, locale) for path in (prior, result))
    if from_label and to_label and literal(from_label) == literal(to_label):
        return result
    return None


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
    matcher = AssortmentFields(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    cases = list(normalized_rows(config["panel"]))
    changes = []
    exact_before = exact_after = wrong_before = wrong_after = reviews_before = reviews_after = 0
    for case in cases:
        original = case["prediction"]
        expected = case["expected"]
        replacement = same_caption_alternative(case, catalog, matcher) or original
        exact_before += bool(expected and original == expected)
        exact_after += bool(expected and replacement == expected)
        wrong_before += bool(original and original != expected)
        wrong_after += bool(replacement and replacement != expected)
        reviews_before += not expected and original is None
        reviews_after += not expected and replacement is None
        if replacement != original:
            changes.append({"id": case["id"], "group": case["group"], "reference": original,
                            "challenger": replacement, "expected": expected, "original_evidence": case["evidence"],
                            "match_with_original_titles": matcher.match(case["evidence"]),
                            "scope": case["scope"]})
    output = FOLDER / f"{config['id']}.json"
    result = {"catalog": catalog.version, "records": len(cases), "groups": len({case["group"] for case in cases}),
              "baseline": {"exact": exact_before, "wrong": wrong_before, "controls_reviewed": reviews_before},
              "challenger": {"exact": exact_after, "wrong": wrong_after, "controls_reviewed": reviews_after},
              "exact_gains": sum(change["challenger"] == change["expected"] for change in changes),
              "exact_regressions": sum(change["reference"] == change["expected"] for change in changes),
              "changes": changes, "new_model_forwards": 0, "seconds": monotonic() - started}
    write_json(output, result)
    update_current(phase=f"Replayed exact hierarchy corroboration on {len(cases)} same-caption decisions",
                   hill_metrics={"matched cases": len(cases), "changed decisions": len(changes)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
