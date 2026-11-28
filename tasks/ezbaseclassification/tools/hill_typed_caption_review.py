"""Refer exact duplicate offers to review when sold hierarchy is missing or conflicting."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys
from time import monotonic

from baseline import summarize
from breadth_datasets import WORDS
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_department_collision_panel import STYLES
from hill_evaluate import paired_measures
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import HIERARCHY_FIELDS
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


def review_reason(case, decision, catalog, title_fields, description_fields):
    locale = decision.get("choice_locale") or case["language"]
    if locale not in STYLES or not decision["prediction"]:
        return None
    title, description, unit_text = STYLES[locale]
    names = title_fields | {literal(title)}
    descriptions = description_fields | {literal(description)}
    neutral = {literal(unit_text).rstrip("."), literal(WORDS[locale][4]).rstrip(".")}
    fields = defaultdict(set)
    for chunk in case["evidence"].split(" | "):
        key, separator, value = chunk.partition(": ")
        if not separator or not value:
            return None
        fields[literal(key)].add(literal(value))
    captions = {value for key in names for value in fields.get(key, ())}
    if len(captions) != 1:
        return None
    caption = next(iter(captions))
    labels = [catalog.labels(path, locale) for path in decision["menu"]]
    options = [(path.rpartition("/")[0], literal(levels[2])) for path, levels in zip(decision["menu"], labels, strict=True)
               if all(levels) and literal(levels[-1]) == caption]
    if len({family for family, _ in options}) < 2:
        return None
    if fields.keys() <= names | descriptions and all(value.rstrip(".") in neutral for key in descriptions
                                                       for value in fields.get(key, ())):
        return "unqualified duplicate caption"
    group_field = literal(HIERARCHY_FIELDS[locale][2])
    groups = fields.get(group_field, set())
    if len(groups) == 2 and groups <= {group for _, group in options}:
        return "conflicting named product groups"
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
    panel = {case["id"]: case for case in normalized_rows(config["panel"])}
    names, descriptions = (set(map(literal, fields)) for fields in (TITLE_FIELDS, DESCRIPTION_FIELDS))
    pairs, changes, by_scope = [], [], defaultdict(list)
    seen = set()
    for item in source_rows(config["trace"]):
        original = item["reference"]
        identity = original["id"]
        source = panel[identity]
        if (identity in seen or source["evidence"] != item["evidence"] or
                any(original[key] != source[key] for key in ("group", "expected", "menu", "language", "format"))):
            raise ValueError("The decision and frozen article differ")
        seen.add(identity)
        reason = review_reason(source, {**original, "choice_locale": item["choice_locale"]},
                               catalog, names, descriptions)
        candidate = {**original, "prediction": None} if reason in config["review_reasons"] else original
        pair = original, candidate
        pairs.append(pair)
        by_scope[source["scope_evidence"]].append(pair)
        if original["prediction"] != candidate["prediction"]:
            changes.append({"id": identity, "group": source["group"], "expected": source["expected"],
                            "evidence": source["evidence"], "language": source["language"],
                            "previous_path": original["prediction"], "reason": reason})
    if seen != panel.keys():
        raise ValueError("The comparison requires an archived outcome for every frozen group")

    def metrics(records):
        return {"baseline": summarize(before for before, _ in records),
                "challenger": summarize(after for _, after in records), "paired": paired_measures(records)}

    output = FOLDER / f"{config['id']}.json"
    result = {"catalog": catalog.version, **metrics(pairs), "by_scope": {key: metrics(value) for key, value in by_scope.items()},
              "changes": changes, "new_model_forwards": 0, "seconds": monotonic() - started}
    write_json(output, result)
    update_current(phase=f"Replayed scoped duplicate-caption reviews on {len(pairs)} fixed model outcomes",
                   hill_metrics={"matched cases": len(pairs), "new reviews": len(changes)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
