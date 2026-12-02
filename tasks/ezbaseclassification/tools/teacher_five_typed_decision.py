"""Test unique catalog type-and-qualifier support on structured evidence."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.catalog import terms
from teacher_five_scope import decision
from teacher_wide_numeric import Catalog
from teacher_wide_order_stability import pair


NAMES = {"name", "naam", "bezeichnung", "designation", "article name", "articlename", "product name"}
DESCRIPTIONS = {"description", "omschrijving", "beschreibung"}
ATTRIBUTES = {"ausführung", "ausfuhrung", "bauhöhe", "bauhohe", "material", "werkstoff", "norm",
              "oberfläche", "oberflache", "anschluss", "antrieb", "bauform", "klasse", "abmessung",
              "materiaal", "afwerking", "uitvoering", "maat", "normering", "aansluiting", "uitlezing",
              "ordered specification", "mounting", "finish", "construction", "configuration",
              "filter class", "wheel material", "tread material", "standard", "profile", "class",
              "matiere", "matière", "norme", "execution", "exécution", "traitement", "montage",
              "forme", "tension", "angle", "paroi", "fixation", "materiau", "matériau"}
AMBIGUITY = re.compile(
    r"\b(?:option [ab]|ausführung [ab]|keuzelijst|for reference only|nicht im lieferumfang)\b|"
    r"\b(?:variante commandée|bestellte ausführung|ordered component|gekozen uitvoering)\s*:"
    r"\s*(?:inconnue|unbekannt|unspecified|onbekend)\b",
    re.I,
)
ONE_DIGIT = re.compile(r"(?<!\w)[0-9](?!\w)")


def words(text):
    return set(terms(text)) | set(ONE_DIGIT.findall(text))


def evidence_fields(text):
    names, attributes = set(), set()
    for part in text.split(" | "):
        key, separator, tail = part.partition(": ")
        if not separator:
            continue
        key = key.strip().casefold()
        if key in DESCRIPTIONS:
            inside, inner_separator, rest = tail.partition(": ")
            if inner_separator:
                key, tail = inside.strip().casefold(), rest
            elif tail:
                names.add(tuple(terms(tail)))
        if key in NAMES and tail:
            names.add(tuple(terms(tail)))
        elif key in ATTRIBUTES:
            attributes.update(words(tail))
    return names, attributes


class TypedSupport:
    def __init__(self, catalog):
        self.index = defaultdict(lambda: defaultdict(list))
        for leaf in catalog.leaves:
            for locale, caption in catalog.nodes[leaf].items():
                name, comma, qualifier = caption.partition(", ")
                subject = frozenset(words(name))
                required = frozenset(words(qualifier))
                if comma and subject and required and subject.isdisjoint(required):
                    self.index[locale][min(subject)].append((subject, required, leaf))

    def select(self, evidence, locale):
        if AMBIGUITY.search(evidence):
            return None
        names, attributes = evidence_fields(evidence)
        if len(names) != 1 or not attributes:
            return None
        subject = set(next(iter(names)))
        matches = []
        for seed in subject:
            for expected, qualifiers, leaf in self.index[locale].get(seed, ()):
                if expected <= subject and qualifiers <= attributes:
                    matches.append((len(expected) + len(qualifiers), leaf))
        if not matches:
            return None
        strength = max(score for score, _ in matches)
        winners = {leaf for score, leaf in matches if score == strength}
        return next(iter(winners)) if len(winners) == 1 else None


def rows_for(config, cohort, catalog):
    result = read_json(ROOT / cohort["scores"])
    if result["catalog"] != catalog.version or result["adapters"]["reference"] != config["reference"]:
        raise ValueError("Baseline score fingerprint differs")
    before, alternate = (result["panels"][cohort[key]]["cases"] for key in ("before", "alternate"))
    return zip(read_json(ROOT / cohort["rows"]), pair(before, alternate, "reference", 0.5), strict=True)


def measure(config, cohort, catalog, support):
    metrics = {arm: Counter(eligible=0, exact=0, wrong=0, controls=0, reviewed=0, abstained=0,
                            recognized=0, changed=0) for arm in config["settings"]}
    changes = defaultdict(list)
    total = 0
    for row, scored in rows_for(config, cohort, catalog):
        if (row["id"], row["paths"], row["expected"]) != (scored["id"], scored["paths"], scored["expected"]):
            raise ValueError("Saved score menus or rows differ")
        total += 1
        expected = row["expected"]
        alternative = support.select(row["evidence"], catalog.language(row["language"]))
        baseline = decision(scored)
        board = scored["scores"]["combined"]
        best_value = max(board[1:])
        alt_value = board[row["paths"].index(alternative) + 1] if alternative in row["paths"] else None
        for arm, requirements in config["settings"].items():
            choice = baseline
            if requirements and alt_value is not None and (baseline is None or requirements["allow_override"]):
                if best_value - alt_value <= requirements["class_tolerance"] and alt_value - board[0] >= requirements["review_gap"]:
                    choice = alternative
            metric = metrics[arm]
            if expected:
                metric.update(eligible=1, exact=choice == expected, wrong=choice not in (None, expected),
                              abstained=choice is None)
            else:
                metric.update(controls=1, reviewed=choice is None)
            metric.update(recognized=alternative is not None, changed=choice != baseline)
            if alternative or choice != baseline:
                changes[arm].append({"id": row["id"], "expected": expected, "anchor": alternative,
                                     "before": baseline, "after": choice, "available": alt_value is not None})
    return {"metrics": metrics, "trace": changes, "rows": total}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Input changed: {name}")
    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    detector = TypedSupport(catalog)
    panels = {name: measure(config, cohort, catalog, detector) for name, cohort in config["panels"].items()}
    elapsed = perf_counter() - started
    amount = sum(panel["rows"] for panel in panels.values())
    write_json(ROOT / config["output"], {"panels": panels, "paired_cases": amount, "seconds": elapsed,
        "paired_cases_per_minute": amount * 60 / elapsed})


if __name__ == "__main__":
    main()
