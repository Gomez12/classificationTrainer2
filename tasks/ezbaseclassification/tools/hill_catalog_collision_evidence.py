"""Audit original evidence for measured catalog choices with identical captions."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import AssortmentFields
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


def typed_values(text):
    fields = defaultdict(set)
    for chunk in text.split(" | "):
        key, separator, value = chunk.partition(": ")
        if separator and value:
            fields[literal(key)].add(literal(value))
    return fields


def audit_cue(text, case, catalog, typed):
    expected, issued = case["expected"], case["prediction"]
    if path := typed.match(text) or typed.agreement.inspect(text).corroborated:
        return "corroborated target" if path == expected else "corroborated another path", path
    fields = typed_values(text)
    proposals = []
    for key, (level, locale) in typed.levels.items():
        if len(fields[key]) != 1:
            continue
        value = next(iter(fields[key]))
        a, b = (catalog.labels(path, locale)[level] for path in (expected, issued))
        if a and b and literal(a) != literal(b) and value in {literal(a), literal(b)}:
            proposals.append((level, value == literal(a)))
    if proposals and all(supports for _, supports in proposals):
        return "typed context supports target", proposals
    if proposals:
        return "typed context disagrees or conflicts", proposals
    return "no exact typed cue for this collision", None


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
    typed = AssortmentFields(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    source_groups = defaultdict(list)
    for case in normalized_rows(config["misses"]):
        if case["mechanism"] == "same terminal caption":
            source_groups[case["source"]].append(case)
    cache, recovered, by_scope = {}, [], defaultdict(Counter)
    examples = defaultdict(list)
    for trace, cases in source_groups.items():
        source = config["source_sets"].get(trace)
        if source and source["path"] not in cache:
            cache[source["path"]] = {row["id"]: row for row in normalized_rows(source) if "evidence" in row}
        for case in cases:
            group = case["scope"]
            by_scope[group]["cases"] += 1
            cross_department = case["expected"].split("/")[0] != case["prediction"].split("/")[0]
            by_scope[group]["cross department"] += cross_department
            row = cache.get(source["path"], {}).get(case["id"]) if source else None
            if row is None:
                by_scope[group]["no frozen case located"] += 1
                continue
            if any(row[field] != case[field] for field in ("expected", "group")):
                raise ValueError("Candidate source evidence differs from the recorded case identity")
            if "menu" in row and row["menu"] != case["menu"]:
                by_scope[group]["evidence menu differs"] += 1
                continue
            text = row["evidence"]
            cue, proof = audit_cue(text, case, catalog, typed)
            by_scope[group][cue] += 1
            by_scope[group]["restored original evidence"] += 1
            full = {**case, "evidence": text, "source_fixture": source, "cue": cue, "cue_proof": proof,
                    "cross_department": cross_department, "reference_menu_recorded": "menu" in row}
            recovered.append(full)
            if len(examples[cue]) < 3:
                examples[cue].append(full)
    path = FOLDER / f"{config['id']}.json"
    rows = persist(FOLDER / f"{config['id']}-recovered-evidence.jsonl.gz", recovered)
    total = Counter()
    for counts in by_scope.values():
        total.update(counts)
    result = {"catalog": catalog.version, "counts": total, "by_scope": by_scope,
              "recovered": rows, "examples": examples, "new_model_forwards": 0,
              "seconds": monotonic() - started}
    write_json(path, result)
    update_current(phase=f"Reviewed source cues for {len(recovered)} wrong same-caption catalog decisions",
                   hill_metrics=dict(total), provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)},
                   device="cpu")


if __name__ == "__main__":
    main()
