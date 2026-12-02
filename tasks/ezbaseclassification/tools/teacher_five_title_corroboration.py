"""Measure exact-name corroboration on baseline reviews with matched scores."""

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


TITLE_FIELDS = {"name", "title", "article name", "articlename", "productname", "productnaam", "naam", "bezeichnung"}
DETAIL_FIELDS = {"description", "omschrijving", "description long", "beschreibung", "specification", "specification 1"}
AMBIGUOUS = re.compile(r"\b(?:variante non précisée|version choisie|welke uitvoering|keuze ontbreekt|"
                       r"gewählte ausführung|bestellte ausführung|chosen variant|ordered variant is missing|"
                       r"for reference only|nicht im lieferumfang|niet meegeleverd|non fourni)\b", re.I)


def fields(evidence):
    names, details = set(), set()
    for part in evidence.split(" | "):
        label, separator, value = part.partition(": ")
        if separator and value:
            key = label.strip().casefold()
            if key in TITLE_FIELDS:
                names.add(tuple(terms(value)))
            elif key in DETAIL_FIELDS:
                details.add(tuple(terms(value)))
    return names, details


def catalog_titles(catalog):
    per_locale = defaultdict(lambda: defaultdict(set))
    for leaf in catalog.leaves:
        for locale, label in catalog.nodes[leaf].items():
            words = tuple(terms(label))
            if len(words) >= 2:
                per_locale[locale][words].add(leaf)
    return {locale: {words: next(iter(paths)) for words, paths in labels.items() if len(paths) == 1}
            for locale, labels in per_locale.items()}


def corroborated(evidence, locale, names):
    if AMBIGUOUS.search(evidence):
        return None, False
    titles, details = fields(evidence)
    if len(titles) != 1:
        return None, False
    title = next(iter(titles))
    leaf = names.get(locale, {}).get(title)
    if leaf is None:
        return None, False
    echoed = any(any(detail[index:index + len(title)] == title for index in range(min(5, len(detail))))
                  for detail in details)
    return leaf, echoed


def evaluate(rows, scores, catalog, names, settings):
    results = {name: Counter(eligible=0, exact=0, wrong=0, abstained=0, controls=0, reviewed=0,
                             activations=0, newly_exact=0, newly_wrong=0) for name in settings}
    edits = {name: [] for name in settings}
    for row, scored in zip(rows, scores, strict=True):
        if (row["id"], row["expected"], row["paths"]) != (scored["id"], scored["expected"], scored["paths"]):
            raise ValueError("Archived scores differ from source identity or menu")
        expected = row["expected"]
        baseline = decision(scored)
        leaf, supported = corroborated(row["evidence"], catalog.language(row["language"]), names)
        logits = scored["scores"]["combined"]
        choices = logits[1:]
        top = max(range(len(choices)), key=choices.__getitem__)
        favoured = leaf == row["paths"][top]
        gap = choices[top] - logits[0]
        for method, setting in settings.items():
            assigned = baseline
            if (setting and baseline is None and favoured and (supported or not setting["require_echo"])
                    and gap >= setting["review_gap"]):
                assigned = leaf
            current = results[method]
            if expected:
                current.update(eligible=1, exact=assigned == expected, wrong=assigned not in (None, expected),
                               abstained=assigned is None)
            else:
                current.update(controls=1, reviewed=assigned is None)
            if assigned != baseline:
                current.update(activations=1, newly_exact=bool(expected and assigned == expected),
                               newly_wrong=assigned != expected)
                edits[method].append({"id": row["id"], "expected": expected, "new": assigned, "language": row["language"],
                                      "review_margin": gap, "title_echo": supported})
    return {"metrics": results, "changes": edits}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Input changed: {name}")
    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    names = catalog_titles(catalog)
    by_panel, amount = {}, 0
    for name, panel in config["panels"].items():
        archive = read_json(ROOT / panel["scores"])
        if archive["catalog"] != catalog.version or archive["adapters"]["reference"] != config["reference"]:
            raise ValueError("Saved scores do not describe the expected incumbent")
        originals, alternatives = (archive["panels"][panel[key]]["cases"] for key in ("before", "rotated"))
        aligned = pair(originals, alternatives, "reference", 0.5)
        cases = read_json(ROOT / panel["rows"])
        result = evaluate(cases, aligned, catalog, names, config["settings"])
        result["cases"] = len(cases)
        amount += result["cases"]
        by_panel[name] = result
    elapsed = perf_counter() - started
    write_json(ROOT / config["output"], {"paired_cases": amount, "seconds": elapsed,
        "paired_cases_per_minute": amount * 60 / elapsed, "panels": by_panel})


if __name__ == "__main__":
    main()
