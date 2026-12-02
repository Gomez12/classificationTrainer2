"""Select paired catalog labels with matching component specifications."""

import argparse
from collections import Counter
import csv
from itertools import combinations
from pathlib import Path
import re

from align_terms import SOURCES, candidates, labels
from five_supplier_screen import NUMBER, normalize, records


LANGUAGES = ("nl", "fr", "en")
FEATURES = (
    (r"\b(?:thermisch|vuur)verzinkt\b|\bthermisch verzinkt\b",
     r"galvanis\w* à chaud", r"hot[ -]dip[ -]galvani\w*"),
    (r"\bverzinkt\b", r"\b(?:galvanis\w*|zingu\w*)\b",
     r"\b(?:galvani\w*|zinc[ -]plated|zinc[ -]coated|zinc[ -]plate)\b"),
    (r"\b(?:rvs|roestvast\w*|roestvrij\w*)\b", r"\b(?:inox\w*|inoxydable)\b", r"\bstainless\b"),
    (r"\bverchroomd\b", r"\bchromé\w*\b", r"\bchrome[ -]plated\b"),
    (r"\b(?:onverzinkt|onbehandeld)\b", r"\b(?:brut\w*|non galvanisé\w*|non traité\w*)\b",
     r"\b(?:uncoated|untreated|ungalvani\w*|plain steel)\b"),
    (r"\b(?:set|sets)\b", r"\b(?:jeu\w*|ensemble\w*|assortiment\w*|kit\w*|lot\w*)\b",
     r"\b(?:set\w*|kit\w*|assortment\w*)\b"),
    (r"(?:staal\b|\brvs\b|\broestvast\w*|\broestvrij\w*)", r"\b(?:acier\w*|inox\w*)\b", r"\bsteel\b"),
    (r"\bmessing\w*\b", r"\blaiton\w*\b", r"\bbrass\b"),
    (r"\bkoper\w*\b", r"\bcuivre\w*\b", r"\bcopper\b"),
    (r"\baluminium\b", r"\baluminium\b", r"\balumini?um\b"),
    (r"\bkunststof\b|\bplastic\b", r"\bplastique\w*\b", r"\bplastics?\b"),
)


def agreeing(texts):
    signatures = [Counter(NUMBER.findall(text.replace(",", "."))) for text in texts]
    if any(signature != signatures[0] for signature in signatures[1:]):
        return False
    for rule in FEATURES:
        values = [bool(re.search(pattern, text.casefold())) for pattern, text in zip(rule, texts, strict=True)]
        if any(values) and not all(values):
            return False
    return True


def select(protected):
    tables = {language: labels(name) for language, name in SOURCES.items()}
    for parent, possibilities in candidates(tables).items():
        qualified = []
        for item in possibilities:
            label_id, _, context, *texts = item
            if any(normalize(text) in protected for text in texts) or not agreeing(texts):
                continue
            if not all(4 <= len(text) <= 125 for text in texts):
                continue
            features = sum(len(set(text.split())) for text in texts)
            qualified.append((features, int(label_id), context, texts))
        if qualified:
            _, label_id, context, texts = max(qualified)
            yield f"catalog-family-{parent}", label_id, context, dict(zip(LANGUAGES, texts, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--protect", type=Path, action="append", required=True)
    args = parser.parse_args()
    protected = {
        normalize(row[language])
        for path in args.protect
        for row in records(path)
        for language in (*LANGUAGES, "de")
        if row.get(language)
    }
    with args.output.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination, delimiter="\t", lineterminator="\n")
        writer.writerow(("group", "class_id", "context", "sourcelanguage", "targetlanguage", "text", "reference"))
        groups = 0
        for group, label, context, texts in select(protected):
            for source, target in combinations(LANGUAGES, 2):
                writer.writerow((group, label, f"Product catalog terminology: {context}", source, target,
                                 texts[source], texts[target]))
            groups += 1
    print(f"{groups} groups, {3 * groups} bilingual pairs, {6 * groups} directed requests")


if __name__ == "__main__":
    main()
