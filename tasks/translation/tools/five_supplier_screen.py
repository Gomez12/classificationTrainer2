"""Screen candidate supplier translation pairs against trusted parallel text."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import chain, combinations
from math import log2
from pathlib import Path
import re


LANGUAGES = ("nl", "en", "fr")
WORD = re.compile(r"[^\W\d_]{2,}", re.UNICODE)
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
FILLER = {
    "nl": set("de het een en van voor met in is zijn op te aan bij door uit als of".split()),
    "en": set("the a an and of for with in is are on to at by from as or it".split()),
    "fr": set("le la les un une et de des du pour avec dans est sont sur à au aux par en ou".split()),
}


def words(text, language):
    return set(WORD.findall(text.casefold())) - FILLER[language]


def normalize(text):
    return " ".join(WORD.findall(text.casefold()))


def records(path):
    with path.open(encoding="utf-8", newline="") as source:
        yield from csv.DictReader(source, delimiter="\t")


def learn(paths, languages):
    frequency = {lang: Counter() for lang in languages}
    overlap = defaultdict(Counter)
    for path in paths:
        for row in records(path):
            present = {lang: words(row[lang], lang) for lang in languages}
            for lang, terms in present.items():
                frequency[lang].update(terms)
            for lang, target in combinations(languages, 2):
                for term in present[lang]:
                    overlap[lang, target, term].update(present[target])
    lexicon = {}
    for (lang, target, term), counts in overlap.items():
        translations = {
            other: count / (frequency[lang][term] * frequency[target][other]) ** 0.5
            for other, count in counts.items()
            if count >= 2
        }
        lexicon[lang, target, term] = {other for other, score in translations.items() if score >= 0.19}
    return frequency, lexicon


def language_margin(text, expected, frequency):
    tokens = [term for term in WORD.findall(text.casefold()) if any(
        term in FILLER[lang] or frequency[lang][term] >= 4 for lang in frequency)]
    scores = {
        lang: sum(log2(1 + frequency[lang][term] + 32 * (term in FILLER[lang]))
                  for term in tokens) for lang in frequency
    }
    return (scores[expected] - max(scores[lang] for lang in frequency if lang != expected)) / max(len(tokens), 1)


def pair_score(row, frequency, lexicon):
    lang, target_lang = row["sourcelanguage"], row["targetlanguage"]
    source, target = row["text"], row["reference"]
    if not 0.73 <= len(source) / len(target) <= 1.36:
        return None
    if Counter(NUMBER.findall(source.replace(",", "."))) != Counter(NUMBER.findall(target.replace(",", "."))):
        return None
    if min(language_margin(source, lang, frequency), language_margin(target, target_lang, frequency)) < 0.28:
        return None
    source_terms, target_terms = words(source, lang), words(target, target_lang)
    observed = sum(bool(target_terms & lexicon.get((lang, target_lang, term), set())) for term in source_terms)
    shared = source_terms & target_terms
    score = (observed + 0.35 * len(shared)) / max(5, len(source_terms))
    if observed >= 2 and score >= 0.18:
        return score
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--additional-pairs", type=Path, action="append", default=[])
    parser.add_argument("--lexicon", type=Path, action="append", required=True)
    parser.add_argument("--protect", type=Path, action="append", required=True)
    parser.add_argument("--protect-suppliers", type=Path, required=True)
    opts = parser.parse_args()
    frequency, lexicon = learn(opts.lexicon, LANGUAGES)
    protected_ids = set()
    protected_text = set()
    for path in opts.protect:
        for row in records(path):
            protected_ids.add(row["group"].rsplit("-", 1)[-1])
            protected_text.update(normalize(row[lang]) for lang in (*LANGUAGES, "de") if row.get(lang))
    protected_suppliers = {row["supplier"] for row in records(opts.protect_suppliers) if row["supplier"]}
    selected = []
    for row in chain.from_iterable(records(path) for path in (opts.pairs, *opts.additional_pairs)):
        if row["supplier"] in protected_suppliers or row["group"] in protected_ids or protected_text.intersection(
            normalize(row[name]) for name in ("text", "reference")
        ):
            continue
        score = pair_score(row, frequency, lexicon)
        if score is not None:
            selected.append((score, row))
    with opts.output.open("w", encoding="utf-8", newline="") as destination:
        columns = ("group", "supplier", "sourcelanguage", "targetlanguage", "context", "text", "reference")
        writer = csv.DictWriter(destination, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        supplier_counts = Counter()
        seen_groups = set()
        seen_templates = set()
        for score, row in sorted(selected, key=lambda item: (-item[0], item[1]["group"])):
            supplier = row["supplier"]
            direction = row["sourcelanguage"], row["targetlanguage"]
            group = row["group"], direction
            template = (supplier, direction, normalize(row["text"]), normalize(row["reference"]))
            if supplier_counts[supplier, direction] >= 120 or group in seen_groups or template in seen_templates:
                continue
            seen_groups.add(group)
            seen_templates.add(template)
            writer.writerow({**row, "group": f"supplier-group-{row['group']}", "context": "Industrial product catalog"})
            supplier_counts[supplier, direction] += 1
    print(f"{sum(supplier_counts.values())} eligible pairs across {len({supplier for supplier, _ in supplier_counts})} suppliers")
    directions = Counter()
    for (_, direction), count in supplier_counts.items():
        directions["-".join(direction)] += count
    print(dict(directions))


if __name__ == "__main__":
    main()
