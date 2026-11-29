"""Measure qualifier-based option recall on the current native preview menus."""

import argparse
from collections import Counter
from itertools import islice
from pathlib import Path
import re
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_model import assert_inputs, bounded_stop
from hill_native_retrieval import merge_menu
from hill_qualified_leaf_recall import QualifiedOptions
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference, terms
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.sold_subject import SPEC_FIELDS
from teacher import FOLDER, PROGRESS, update_current

from runtime.retrieval import ProductSearch
from runtime.role_retrieval import product_fields


SPECIFICATION_SENTENCE = re.compile(r"[.!?](?=\s|$)")


def product_fields_with_specifications(evidence):
    title, description, attributes = product_fields(evidence)
    specifications = []
    for chunk in evidence.split(" | "):
        key, separator, value = chunk.partition(": ")
        if separator and SPEC_FIELDS.fullmatch(literal(key).removeprefix("product property ")):
            end = next(islice(SPECIFICATION_SENTENCE.finditer(value), 1, 2), None)
            lead = (value[:end.end()] if end else value).strip()
            if lead:
                specifications.append(lead)
    if specifications:
        context = ". ".join(specifications)[:280].rstrip(". ")
        description = ". ".join(filter(None, (context, description)))
    return title, description, attributes


def measure(config, catalog, stop):
    fields = product_fields_with_specifications if config.get("with_specifications") else product_fields
    method = QualifiedOptions(catalog, ProductSearch(catalog), terms, fields)
    for name, descriptor in config["panels"].items():
        summary, missing = Counter(), []
        for row in rows(descriptor):
            if monotonic() >= stop:
                raise TimeoutError("The qualifier option comparison did not complete")
            baseline, target = row["menu"], row["expected"]
            ordered, pool, title = method.rank(row, baseline)
            reserve = merge_menu(baseline[:7], ordered[:1], baseline)
            inserted = target in reserve and target not in baseline
            dropped = target in baseline and target not in reserve
            forbidden = row.get("forbidden_reference")
            summary.update({
                "records": 1, "verified_exact": bool(target), "baseline_exact_offered": target in baseline,
                "reserve_exact_offered": target in reserve, "exact_added": inserted, "exact_removed": dropped,
                "top_two_additions_include_exact": target in ordered[:2], "menu_changed": baseline != reserve,
                "known_wrong_added": forbidden in reserve and forbidden not in baseline,
            })
            if target and target not in baseline:
                missing.append({"id": row["id"], "group": row["group"], "evidence": row["evidence"],
                                "target": target, "in_lexical_pool": target in pool, "in_title_pool": target in title,
                                "ordered_qualifier_rank": ordered.index(target) + 1 if target in ordered else None,
                                "reserved": reserve, "best_new": ordered[:2]})
        yield name, dict(summary), missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=25)
    _, _, catalog, _, _, _ = load_reference("cpu")
    outcomes = list(measure(config, catalog, stop))
    output = FOLDER / f"{config['id']}.json"
    missed = persist(output.with_suffix(".jsonl.gz"), ({"cohort": name, **row}
                    for name, _, records in outcomes for row in records))
    metrics = {name: summary for name, summary, _ in outcomes}
    write_json(output, {"catalog": catalog.version, "cohorts": metrics, "missing_trace": missed,
                        "new_model_forwards": 0, "seconds": monotonic() - started})
    sum_key = lambda key: sum(view[key] for view in metrics.values())
    update_current(phase="Compared qualifier-reserved options on current frozen source menus",
                   hill_metrics={"matched menus": sum_key("records"), "exact options added": sum_key("exact_added"),
                                 "exact options removed": sum_key("exact_removed")}, device="cpu",
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
