"""Audit why archived catalog cases review despite an offered exact option."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_department_collision_panel import STYLES
from hill_model import OPTION_SYMBOLS, assert_inputs
from hill_same_caption_hierarchy_replay import qualified_path
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import AssortmentFields
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


def normalize_named_title(evidence, locale):
    if locale not in STYLES:
        return evidence
    title = literal(STYLES[locale][0])
    parts = []
    for chunk in evidence.split(" | "):
        field, separator, value = chunk.partition(": ")
        parts.append(f"Name: {value}" if separator and literal(field) == title else chunk)
    return " | ".join(parts)


def score_category(case):
    if case["answer"] == "X":
        return "model ranked review first"
    if not case["answer"] or case["answer"] not in OPTION_SYMBOLS[:len(case["menu"])]:
        return "model answer unavailable"
    selected = case["menu"][OPTION_SYMBOLS.index(case["answer"])]
    if selected == case["expected"]:
        return "correct option ranked first below margin"
    return "different option ranked first below margin"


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
    groups = defaultdict(list)
    for case in normalized_rows(config["misses"]):
        if case["mechanism"] == "model review despite exact option":
            groups[case["source"]].append(case)
    cache, restored = {}, []
    results, examples, by_scope = Counter(), defaultdict(list), defaultdict(Counter)
    for trace, cases in groups.items():
        source = config["source_sets"].get(trace)
        if source and source["path"] not in cache:
            cache[source["path"]] = {row["id"]: row for row in normalized_rows(source) if "evidence" in row}
        for case in cases:
            category = score_category(case)
            results[category] += 1
            by_scope[case["scope"]][category] += 1
            row = cache.get(source["path"], {}).get(case["id"]) if source else None
            if row is None:
                results["original text unavailable"] += 1
                continue
            if any(row[field] != case[field] for field in ("expected", "group")):
                raise ValueError("The original text belongs to a different scored case")
            if "menu" in row and row["menu"] != case["menu"]:
                results["frozen menu differs"] += 1
                continue
            locale = case.get("choice_locale") or case["fixture_language"]
            text = row["evidence"]
            existing = qualified_path(text, matcher)
            localized = qualified_path(normalize_named_title(text, locale), matcher)
            if existing and localized != existing:
                results["localized additional title disagrees with existing evidence"] += 1
                localized = None
            if localized == case["expected"]:
                by_scope[case["scope"]]["exact named hierarchy supports target"] += 1
                results["exact named hierarchy supports target"] += 1
                results["support found via localized alias"] += existing != localized
            elif localized:
                results["exact named hierarchy supports another path"] += 1
            full = {**case, "evidence": text, "source_fixture": source, "score_category": category,
                    "qualified_hierarchy": localized, "match_before_title_alias": existing}
            restored.append(full)
            key = f"{category} / {'qualified' if localized == case['expected'] else 'unqualified'}"
            if len(examples[key]) < 3:
                examples[key].append(full)
    output = FOLDER / f"{config['id']}.json"
    records = persist(FOLDER / f"{config['id']}-abstention-evidence.jsonl.gz", restored)
    result = {"catalog": catalog.version, "counts": results, "families": len({case["group"] for case in restored}),
              "by_scope": by_scope, "records": records, "examples": examples, "new_model_forwards": 0,
              "seconds": monotonic() - started}
    write_json(output, result)
    update_current(phase=f"Audited evidence for {len(restored)} offered but unissued exact classes",
                   hill_metrics=dict(results), provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)},
                   device="cpu")


if __name__ == "__main__":
    main()
