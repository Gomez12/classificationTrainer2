"""Review explicitly unselected orders with separately identified catalog alternatives."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys
from time import monotonic

from baseline import summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_evaluate import paired_measures
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


UNSELECTED = {
    "nl-NL": ({"variant ontbreekt", "uitvoering onbekend"},
              r"het artikel kan elk van de onderstaande uitvoeringen zijn[.] welke uitvoering is besteld, is (?:onbekend|niet vermeld)[.]"),
    "de": ({"ausführung unbekannt", "variante nicht ausgewählt"},
           r"der artikel kann eine der unten genannten ausführungen sein[.] die bestellte ausführung ist (?:unbekannt|nicht angegeben)[.]"),
    "en": ({"variant unspecified", "variant not selected"},
           r"the item could be either version below[.] the ordered variant is (?:missing|unspecified)[.]"),
    "fr": ({"version indéterminée", "version non précisée"},
           r"l'article peut être l'une des variantes ci-dessous[.] la variante commandée est (?:inconnue|non précisée)[.]"),
}


def wording(value):
    return literal(value.replace("’", "'"))


def caption_index(catalog):
    entries = defaultdict(set)
    for path in catalog.leaves:
        for locale in UNSELECTED:
            if text := catalog.labels(path, locale)[-1]:
                entries[locale, wording(text)].add(path)
    return entries


def alternatives(evidence, names, descriptions, index):
    titles, bodies = set(), set()
    for part in evidence.split(" | "):
        field, separator, value = part.partition(": ")
        if not separator or not value:
            continue
        key = literal(field)
        if key in names:
            titles.add(wording(value))
        elif key in descriptions:
            bodies.add(wording(value))
    if len(titles) != 1 or len(bodies) != 1:
        return ()
    title, = titles
    body, = bodies
    for locale, (expected_titles, pattern) in UNSELECTED.items():
        if title not in expected_titles:
            continue
        remainder = re.sub(rf"^{pattern}\s+", "", body, count=1)
        if remainder == body or remainder.count(";") != 1:
            continue
        left, right = (part.strip() for part in remainder.split(";"))
        left_paths = index.get((locale, left), set())
        right_paths = index.get((locale, right), set()) | index.get((locale, right.removesuffix(".")), set())
        common = [(a, b) for a in left_paths for b in right_paths
                  if a != b and a.rpartition("/")[0] == b.rpartition("/")[0]]
        if len(common) == 1:
            return common[0]
    return ()


def compare(descriptor, names, descriptions, index):
    rows = {row["id"]: row for row in normalized_rows(descriptor["panel"])}
    seen, changes, pairs = set(), [], []
    counts = Counter()
    for record in source_rows(descriptor["trace"]):
        outcome = record[descriptor["arm"]]
        key = outcome["id"]
        article = rows[key]
        if (key in seen or record["evidence"] != article["evidence"] or outcome["menu"] != article["menu"]
                or any(article[field] != outcome[field] for field in ("group", "expected", "format", "language"))):
            raise ValueError("The unselected variant check requires matching frozen outcomes")
        seen.add(key)
        paths = alternatives(article["evidence"], names, descriptions, index)
        counts["explicitly unselected order with two verified candidates"] += bool(paths)
        if paths:
            counts["both alternatives on the model menu"] += set(paths) <= set(outcome["menu"])
        if paths and outcome["prediction"]:
            changes.append({"id": key, "evidence": article["evidence"], "previous": outcome["prediction"],
                            "expected": article["expected"], "explicit_options": paths})
        after = {**outcome, "prediction": None} if paths else outcome
        pairs.append((outcome, after))
    if seen != rows.keys():
        raise ValueError("Incomplete frozen unordered variant comparison")
    return {"baseline": summarize(a for a, _ in pairs), "challenger": summarize(b for _, b in pairs),
            "paired": paired_measures(pairs), "counts": counts, "changes": changes}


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
    index = caption_index(catalog)
    names, descriptions = set(map(literal, TITLE_FIELDS)), set(map(literal, DESCRIPTION_FIELDS))
    cohorts = {label: compare(item, names, descriptions, index) for label, item in config["cohorts"].items()}
    report = FOLDER / f"{config['id']}.json"
    write_json(report, {"catalog": catalog.version, "cohorts": cohorts, "new_model_forwards": 0,
                        "seconds": monotonic() - started})
    update_current(phase="Replayed more explicit unselected-variant review decisions",
                   provenance={"path": report.relative_to(ROOT).as_posix(), "sha256": digest(report)}, device="cpu")


if __name__ == "__main__":
    main()
