"""Test review recovery using independent sold-title evidence and order ranks."""

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, read_json, write_json
from runtime.catalog import terms
from teacher_context_prior import verify
from teacher_explicit_review import ExplicitReview, update
from teacher_five_scope import decision
from teacher_five_title_corroboration import AMBIGUOUS, TITLE_FIELDS
from teacher_wide_numeric import Catalog
from teacher_wide_order_stability import pair


QUANTITY = re.compile(r"\d\s*(?:mm|cm|kg|ml|lit(?:re|er)s?|l|kW|W|V|m)\b", re.IGNORECASE)
DESCRIPTIONS = {"description", "omschrijving", "beschreibung", "désignation"}
CONNECTORS = {"for", "and", "with", "voor", "met", "en", "de", "pour", "avec", "et", "mit", "aus", "und", "für"}


class CompoundEvidence:
    def __init__(self, catalog):
        self.catalog = catalog
        self.review = ExplicitReview(catalog)
        self.labels = defaultdict(set)
        self.specializations = defaultdict(list)
        for leaf in sorted(catalog.leaves):
            for locale, label in catalog.nodes[leaf].items():
                words = tuple(terms(label))
                if words:
                    self.labels[locale, words].add(leaf)
                    self.specializations[locale, leaf.rsplit("/", 1)[0]].append(words)

    def path(self, article):
        text = article["evidence"]
        language = article["language"]
        if AMBIGUOUS.search(text) or self.review.applies(text, language, article["paths"]):
            return None
        locale = self.catalog.language(language)
        names, descriptions, details = set(), [], set()
        for piece in text.split(" | "):
            key, separator, value = piece.partition(": ")
            if not separator or not value.strip():
                continue
            field = key.strip().casefold()
            words = tuple(terms(value))
            if field in TITLE_FIELDS:
                names.add(words)
            elif field in DESCRIPTIONS:
                descriptions.append(words)
            if field not in {"kind", "brand", "group", "merk", "groep"}:
                details.update(words)
        if len(names) != 1:
            return None
        title, = names
        if not title or (len(title) == 1 and len(title[0]) < 7):
            return None
        exact = self.labels[locale, title]
        if len(exact) != 1 or not QUANTITY.search(text):
            return None
        if not any(words[:len(title)] == title and len(words) > len(title) for words in descriptions):
            return None
        leaf, = exact
        for variant in self.specializations[locale, leaf.rsplit("/", 1)[0]]:
            if len(variant) > len(title) and variant[:len(title)] == title:
                distinctive = set(variant[len(title):]) - CONNECTORS
                if distinctive and distinctive.issubset(details):
                    return None
        return leaf, len(title)


def ranked(row):
    values = row["scores"]
    if "combined" in values:
        logits = values["combined"]
    else:
        logits = values["reference"]
    return sorted(zip(row["paths"], logits[1:], strict=True), key=lambda position: -position[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    verify(config)
    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    source = CompoundEvidence(catalog)
    reports = {}
    for name, entry in config["cohorts"].items():
        rows = read_json(ROOT / entry["source"])
        book = read_json(ROOT / entry["scores"])
        if (book["catalog"], book["adapters"]["reference"]) != (catalog.version, config["reference"]):
            raise ValueError("The baseline model or catalog changed")
        panel = entry.get("panel", name)
        primary, alternate = [book["panels"][panel + suffix]["cases"] for suffix in ("", "-alternate")]
        merged = pair(primary, alternate, "reference", .5)
        strategies = ["reference", *config["settings"]]
        metrics = {key: Counter(eligible=0, exact=0, wrong=0, abstained=0, controls=0, reviewed=0) for key in strategies}
        changes = {key: [] for key in strategies}
        for row, first, second, aligned in zip(rows, primary, alternate, merged, strict=True):
            if any(row[field] != aligned[field] for field in ("id", "paths", "evidence") if field in aligned):
                raise ValueError("One of the model inputs changed")
            before = decision(aligned)
            proposed = source.path(row) if before is None else None
            candidate, size = proposed or (None, 0)
            if candidate:
                leader, confidence = ranked(aligned)[0]
                enough = (leader == candidate and confidence - aligned["scores"]["combined"][0] >= .5
                          and all(candidate in {path for path, _ in ranked(board)[:2]} for board in (first, second)))
                if not enough:
                    candidate = None
            for method in metrics:
                if method == "reference" or (method == "compound" and size != 1):
                    resolved = before
                else:
                    resolved = candidate or before
                update(metrics[method], row["expected"], resolved)
                if before != resolved:
                    changes[method].append({"id":row["id"],"expected":row["expected"],"after":resolved})
        reports[name] = {"metrics": metrics, "changes": changes, "cases":len(rows)}
    write_json(ROOT / config["output"], {"cohorts":reports,"seconds":perf_counter()-started,
                                        "paired_cases":sum(row["cases"] for row in reports.values())})


if __name__ == "__main__":
    main()
