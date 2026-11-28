"""Detect when a corroborated supplied catalog path is missing from the offered choices."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from baseline import summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_abstention_audit import normalize_named_title
from hill_catalog_coverage_inventory import source_rows
from hill_evaluate import paired_measures
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import AssortmentFields
from teacher import FOLDER, RELEASE, update_current


def corroborated(evidence, locale, matcher):
    prepared = normalize_named_title(evidence, locale)
    paths = {matcher.match(prepared), matcher.agreement.inspect(prepared).corroborated}
    paths.discard(None)
    return next(iter(paths)) if len(paths) == 1 else None


def compare(descriptor, matcher, allowed):
    cases = {row["id"]: row for row in normalized_rows(descriptor["panel"])}
    seen, pairs, examples = set(), [], []
    scopes = defaultdict(list)
    counts = Counter()
    for trace in source_rows(descriptor["trace"]):
        outcome = trace[descriptor["arm"]]
        key = outcome["id"]
        case = cases[key]
        if (key in seen or trace["evidence"] != case["evidence"] or
                any(case[field] != outcome[field] for field in ("group", "expected", "language", "format"))):
            raise ValueError("A recorded model outcome belongs to different evidence")
        menu = case[descriptor.get("menu_field", "menu")]
        if outcome["menu"] != menu or set(menu) - allowed:
            raise ValueError("A recorded model outcome uses different catalog choices")
        seen.add(key)
        known = corroborated(case["evidence"], trace["choice_locale"], matcher)
        counts["corroborated exact product paths"] += bool(known)
        missing = known and known not in menu
        counts["corroborated paths missing from menu"] += bool(missing)
        revised = outcome
        if missing and outcome["prediction"]:
            revised = {**outcome, "prediction": None}
            counts["unsupported issues sent to review"] += 1
            if len(examples) < 16:
                examples.append({"id": key, "evidence": case["evidence"], "corroborated_path": known,
                                 "previous_path": outcome["prediction"], "expected": case["expected"]})
        pair = outcome, revised
        pairs.append(pair)
        scopes[case.get("scope_evidence", case["kind"])].append(pair)
    if seen != cases.keys():
        raise ValueError("A frozen omission cohort is missing model decisions")
    return {**metrics(pairs), "counts": counts, "examples": examples,
            "by_scope": {name: metrics(items) for name, items in scopes.items()}}


def metrics(pairs):
    return {"baseline": summarize(a for a, _ in pairs), "challenger": summarize(b for _, b in pairs),
            "paired": paired_measures(pairs)}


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
    allowed = set(catalog.leaves)
    matcher = AssortmentFields(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    cohorts = {key: compare(value, matcher, allowed) for key, value in config["cohorts"].items()}
    report = FOLDER / f"{config['id']}.json"
    write_json(report, {"catalog": catalog.version, "cohorts": cohorts, "new_model_forwards": 0,
                        "seconds": monotonic() - started})
    update_current(phase="Checked whether a corroborated supplied exact path was missing from the options",
                   provenance={"path": report.relative_to(ROOT).as_posix(), "sha256": digest(report)}, device="cpu")


if __name__ == "__main__":
    main()
