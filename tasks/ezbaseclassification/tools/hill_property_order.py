"""Evaluate exact caption composition from a title and explicit product property."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from breadth_datasets import folding
from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import record_measure
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current


PROPERTY_FIELDS = {folding(field) for field in (
    "uitvoering volgens bestelregel", "ordered specification",
    "caractéristique de la version commandée", "merkmal der bestellten Ausführung",
    "uitvoering", "Ausführung", "version", "exécution", "material", "materiaal", "matière",
    "werkstoff", "materiaal/kwaliteit", "materiaalsoort", "finish", "afwerking", "Oberfläche",
    "oppervlaktebescherming", "oppervlak", "surface treatment", "traitement de surface",
)}


class ExplicitPropertyOrder:
    def __init__(self, catalog, title_fields):
        self.title_fields = title_fields
        self.captions = defaultdict(set)
        for leaf in catalog.leaves:
            for locale, caption in catalog.nodes[leaf].items():
                self.captions[locale.split("-")[0], folding(caption)].add(leaf)

    def prioritize(self, evidence, language, menu):
        locale = language.split("-")[0]
        if locale == "und":
            locale = "nl"
        titles, properties = set(), set()
        for field in evidence.split(" | "):
            key, separator, value = field.partition(": ")
            if not separator or not value or len(value) > 160:
                continue
            if key.casefold() in self.title_fields:
                titles.add(folding(value))
            elif folding(key) in PROPERTY_FIELDS:
                properties.add(folding(value))
        if len(titles) != 1 or not properties:
            return menu
        title = next(iter(titles))
        matches = set().union(*(self.captions.get((locale, f"{title} {prop}"), ())
                                for prop in sorted(properties) if prop))
        if len(matches) != 1:
            return menu
        selected = next(iter(matches))
        if selected not in menu or selected == menu[0]:
            return menu
        return [selected, *(leaf for leaf in menu if leaf != selected)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=20)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.product_names import TITLE_FIELDS

    catalog = Catalog(CATALOG)
    rank = ExplicitPropertyOrder(catalog, TITLE_FIELDS)
    reports = {}
    for name, cohort in config["cohorts"].items():
        baseline = {r["id"]: r["menus"]["fused_eight"] for r in normalized_rows(cohort["menus"])}
        summaries = defaultdict(Counter)
        rows, changed = [], []
        for row in normalized_rows(cohort["panel"]):
            if monotonic() >= stop:
                raise TimeoutError("The complete shortlist order audit exceeded its experimental bound")
            evidence, old, expected = row["evidence"], baseline[row["id"]], row["expected"]
            new = rank.prioritize(evidence, row["language"], old)
            for group in ("all", row.get("scope_evidence", row["format"])):
                scores = summaries[group]
                record_measure(scores, new, old, expected)
                scores["prior_first_correct"] += bool(expected and old and old[0] == expected)
                scores["changed"] += new != old
            if new != old:
                changed.append({"id": row["id"], "old_first": old[0], "new_first": new[0],
                                "expected": expected, "source": row["source"]})
            rows.append({"id": row["id"], "menus": {"explicit_property_order": new}})
        if len(rows) != len(baseline) or {row["id"] for row in rows} != baseline.keys():
            raise ValueError("Catalog order comparison altered input identity")
        reports[name] = {"metrics": summaries, "examples": changed[:28],
                         "menus": persist(FOLDER / f"{config['id']}-{name}-menus.jsonl.gz", rows)}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"cohorts": reports, "seconds": monotonic() - started})
    update_current(phase="Audited exact joint title and product property options without changing recall",
                   hill_metrics={name: report["metrics"]["all"]["changed"] for name, report in reports.items()},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
