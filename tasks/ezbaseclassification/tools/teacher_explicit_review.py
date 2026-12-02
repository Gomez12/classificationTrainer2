"""Replay a narrow review rule for explicitly unresolved catalog variants."""

import argparse
import re
from collections import Counter
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, read_json, write_json
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher_context_prior import verify
from teacher_five_order_policy import apply, order_summary
from teacher_five_scope import decision
from teacher_wide_numeric import Catalog
from teacher_wide_order_stability import pair


UNRESOLVED = {
    "en": re.compile(r"(?:the )?(?:ordered|selected|supplied) (?:variant|version) (?:is|remains) "
                     r"(?:unknown|missing|unspecified|not (?:specified|stated|recorded))|"
                     r"(?:which|what) (?:variant|version) (?:was|is) ordered is unknown"),
    "nl": re.compile(r"de bestelde (?:uitvoering|variant) (?:is (?:onbekend|niet (?:gespecificeerd|vermeld))|ontbreekt)|"
                     r"welke (?:uitvoering|variant) is besteld,? is onbekend"),
    "de": re.compile(r"die bestellte (?:ausführung|variante) (?:ist unbekannt|ist nicht (?:angegeben|spezifiziert)|fehlt)|"
                     r"welche (?:ausführung|variante) bestellt wurde, (?:ist unbekannt|ist nicht angegeben)"),
    "fr": re.compile(r"la (?:variante|version) commandée (?:est inconnue|est indéterminée|"
                     r"n['’]est pas (?:indiquée|précisée|renseignée))"),
}
OPTIONS = re.compile(r"(?:variant|variante|uitvoering|ausführung|alternative|option) (?:a|b|1|2)")
DESCRIPTIONS = {"description", "omschrijving", "beschreibung", "désignation"}
AUTHORITIES = {"supplied item", "ordered variant", "ordered specification", "selected variant", "selected version",
               "geleverd artikel", "bestelde uitvoering", "uitvoering volgens bestelregel", "gekozen variant",
               "gelieferter artikel", "bestellte ausführung", "merkmal der bestellten ausführung",
               "article fourni", "article livré", "version commandée", "variante commandée",
               "caractéristique de la version commandée"}


class ExplicitReview:
    def __init__(self, catalog):
        self.catalog = catalog

    def applies(self, evidence, language, paths):
        pattern = UNRESOLVED.get(language.lower().split("-", 1)[0])
        if pattern is None:
            return False
        explicit = False
        options = set()
        for field in evidence.split(" | "):
            key, separator, value = field.partition(": ")
            if not separator or not value.strip():
                continue
            label = literal(key)
            if label in AUTHORITIES:
                return False
            if OPTIONS.fullmatch(label):
                options.add(literal(value))
            if label in DESCRIPTIONS:
                sentences = re.split(r"(?<=[.!?])\s+", value.strip())
                explicit |= any(pattern.fullmatch(literal(sentence.rstrip(".!?"))) for sentence in sentences)
        if not explicit or len(options) < 2:
            return False
        locale = self.catalog.language(language)
        available = {literal(self.catalog.nodes[path][locale]) for path in paths
                     if self.catalog.nodes[path].get(locale)}
        return options.issubset(available)


def update(counts, expected, value):
    if expected:
        counts.update(eligible=1, exact=value == expected, wrong=value not in (None, expected),
                      abstained=value is None)
    else:
        counts.update(controls=1, reviewed=value is None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    verify(config)
    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    review = ExplicitReview(catalog)
    output = {}
    for label, entry in config["cohorts"].items():
        rows = read_json(ROOT / entry["source"])
        scores = read_json(ROOT / entry["scores"])
        if scores["catalog"] != catalog.version or scores["adapters"]["reference"] != config["reference"]:
            raise ValueError("The reference or catalog was changed")
        panel = entry.get("panel", label)
        first, second = [scores["panels"][panel + suffix]["cases"] for suffix in ("", "-alternate")]
        merged = pair(first, second, "reference", .5)
        report = {name: Counter(eligible=0, exact=0, wrong=0, abstained=0, controls=0, reviewed=0)
                  for name in ("reference", "previous-agreement", "explicit-review")}
        changes, activations = [], Counter()
        for article, a, b, row in zip(rows, first, second, merged, strict=True):
            if any(article[k] != row[k] for k in ("id", "expected", "paths")):
                raise ValueError("The evidence and scores are for different cases")
            original = decision(row)
            previous, _ = apply(order_summary(a), order_summary(b), original, config["agreement"])
            activates = review.applies(article["evidence"], article["language"], article["paths"])
            challenger = None if activates else previous
            if activates:
                activations["eligible" if row["expected"] else "review"] += 1
            for name, prediction in zip(report, (original, previous, challenger), strict=True):
                update(report[name], row["expected"], prediction)
            if challenger != previous:
                changes.append({"id": row["id"], "expected": row["expected"], "before": previous, "after": challenger})
        output[label] = {"metrics": report, "activations": activations, "changes": changes, "cases": len(rows)}
    write_json(ROOT / config["output"], {"cohorts": output, "seconds": perf_counter() - started,
                                        "paired_cases": sum(row["cases"] for row in output.values())})


if __name__ == "__main__":
    main()
