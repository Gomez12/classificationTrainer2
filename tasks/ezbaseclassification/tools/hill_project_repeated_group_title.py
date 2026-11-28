"""Remove a repeated family caption from title fields only when the remaining product agrees."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import AssortmentFields
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


def projection(evidence, menu, matcher):
    chunks = [chunk.partition(": ") for chunk in evidence.split(" | ")]
    names = {literal(value) for key, separator, value in chunks
             if separator and value and literal(key) in matcher.names}
    groups = {literal(value) for key, separator, value in chunks
              if separator and value and matcher.levels.get(literal(key), (-1,))[0] == 2}
    if len(names) != 2 or len(groups) != 1 or not groups < names:
        return evidence, None
    text = " | ".join(key + separator + value for key, separator, value in chunks
                      if literal(key) not in matcher.names or literal(value) not in groups)
    path = matcher.match(text)
    return (text, path) if path in menu else (evidence, None)


def prepared_cases(descriptor, matcher):
    archives = {}
    for case in normalized_rows(descriptor):
        projected, path = projection(case["evidence"], case["menu"], matcher)
        if not path:
            yield case, None
            continue
        artifact = case["source_fixture"]
        location = artifact["path"]
        if location not in archives:
            archives[location] = {row["id"]: row for row in normalized_rows(artifact)}
        row = archives[location][case["id"]]
        if any(case[field] != row[field] for field in ("evidence", "group", "expected")):
            raise ValueError("A projected article differs from the historical source record")
        yield case, {**row, "evidence": case["evidence"], "menu": case["menu"],
                     "challenger_evidence": projected, "candidate_menu": case["menu"],
                     "corroborated_option": path, "historical_prediction": case["prediction"]}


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
    matcher = AssortmentFields(catalog, TITLE_FIELDS | {"nom", "dénomination", "artikelbezeichnung", "product"},
                               DESCRIPTION_FIELDS)
    counts = Counter()
    panels = {"protected": [], "catalog-diagnostic": []}
    disagreed = []
    for case, projected in prepared_cases(config["cases"], matcher):
        counts["records checked"] += 1
        if not projected:
            continue
        name = "protected" if case["scope"] == "independent model" else "catalog-diagnostic"
        panels[name].append(projected)
        if projected["corroborated_option"] != case["expected"]:
            disagreed.append({"id": case["id"], "expected": case["expected"],
                              "corroborated_option": projected["corroborated_option"]})
    checkpoint = verify_checkpoint(config["adapter"])
    verify_panel_exposure({row["id"]: row for row in panels["protected"]}, checkpoint)
    result = {}
    for name, cases in panels.items():
        result[name] = {"panel": persist(FOLDER / f"{config['id']}-{name}.jsonl.gz", cases),
                        "families": len({row["group"] for row in cases}),
                        "languages": Counter(row["fixture_language"] for row in cases),
                        "prior_wrong_decisions": len(cases)}
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"catalog": catalog.version, "counts": counts, "panels": result,
                      "disagreed_projections": disagreed, "seconds": monotonic() - started})
    update_current(phase=f"Froze {sum(len(cases) for cases in panels.values())} paired repeated-title evidence variants",
                   hill_metrics={name: p["panel"]["records"] for name, p in result.items()},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
