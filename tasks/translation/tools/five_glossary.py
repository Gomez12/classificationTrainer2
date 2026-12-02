"""Induce task-local terminology cues from repeated aligned supplier phrasing."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import re

from five_supplier_screen import FILLER, records


LANGUAGES = ("nl", "en", "fr", "de")
TOKENS = re.compile(r"[^\W\d_][^\W\d_]+", re.UNICODE)
BOUNDARY = re.compile(r"[.!?;:\n\d]+")
MEASURES = {"mm", "cm", "kg", "kw", "hz", "rpm", "psi", "mm²", "watt"}


def phrases(text, language):
    result = {}
    excluded = FILLER.get(language, set()) | MEASURES
    for segment in BOUNDARY.split(text):
        original = TOKENS.findall(segment)
        lowered = [token.casefold() for token in original]
        for width in (1, 2, 3):
            for i in range(len(lowered) - width + 1):
                terms = lowered[i:i + width]
                if terms[0] in excluded or terms[-1] in excluded:
                    continue
                if width == 1 and len(terms[0]) < 5:
                    continue
                result.setdefault(" ".join(terms), " ".join(original[i:i + width]))
    return result


def align(groups, source_lang, target_lang):
    evidence = defaultdict(lambda: defaultdict(set))
    surface = defaultdict(Counter)
    for group, source, target in groups:
        for lang, text in ((source_lang, source), (target_lang, target)):
            for phrase, rendering in phrases(text, lang).items():
                evidence[lang][phrase].add(group)
                surface[lang, phrase][rendering] += 1
    grouped = defaultdict(list)
    for phrase, postings in evidence[target_lang].items():
        if len(postings) >= 5:
            for group in postings:
                grouped[group].append(phrase)
    candidates = {}
    for phrase, postings in evidence[source_lang].items():
        if not 5 <= len(postings) <= 120:
            continue
        overlap = Counter(term for group in postings for term in grouped[group])
        for translation, matches in overlap.items():
            reverse_count = len(evidence[target_lang][translation])
            if matches < 5 or matches / len(postings) < 0.88 or matches / reverse_count < 0.88:
                continue
            if not 0.45 <= len(translation) / len(phrase) <= 2.5:
                continue
            if phrase == translation:
                continue
            strength = matches / (len(postings) * reverse_count) ** 0.5
            candidates.setdefault(phrase, []).append((strength, translation, matches))
    for phrase, options in candidates.items():
        options.sort(reverse=True)
        strength, translation, matches = options[0]
        if len(options) > 1 and options[1][0] > strength - 0.035:
            continue
        yield (phrase, surface[target_lang, translation].most_common(1)[0][0], round(strength, 4), matches)


def reference_terms(paths):
    result = defaultdict(lambda: defaultdict(set))
    for path in paths:
        for row in records(path):
            for first, second in combinations(LANGUAGES, 2):
                source, target = row[first], row[second]
                source_words, target_words = TOKENS.findall(source.casefold()), TOKENS.findall(target.casefold())
                if any(character.isdigit() for character in source + target):
                    continue
                key, reverse_key = " ".join(source_words), " ".join(target_words)
                if 1 <= len(source_words) <= 5 and 1 <= len(target_words) <= 6 and len(key) >= 6:
                    result[f"{first}-{second}"][key].add(target)
                if 1 <= len(target_words) <= 5 and 1 <= len(source_words) <= 6 and len(reverse_key) >= 6:
                    result[f"{second}-{first}"][reverse_key].add(source)
    return result


def build(supplier, trusted):
    directions = reference_terms(trusted)
    entries = defaultdict(dict)
    for direction, terms in directions.items():
        for source, targets in terms.items():
            if len(targets) == 1:
                entries[direction][source] = {"target": next(iter(targets)), "strength": 1.0,
                                              "authority": "official terminology"}
    pairs = defaultdict(list)
    for row in records(supplier):
        a, b = row["sourcelanguage"], row["targetlanguage"]
        pairs[a, b].append((row["group"], row["text"], row["reference"]))
        pairs[b, a].append((row["group"], row["reference"], row["text"]))
    for (source, target), groups in pairs.items():
        for term, translation, confidence, support in align(groups, source, target):
            entries[f"{source}-{target}"].setdefault(term, {
                "target": translation, "strength": confidence, "support": support,
                "authority": "supplier co-occurrence",
            })
    return dict(entries)


def matches(glossary, request):
    direction = f'{request["sourcelanguage"]}-{request["targetlanguage"]}'
    entries = glossary.get(direction, {})
    found = []
    used = set()
    segments = [TOKENS.findall(segment.casefold()) for segment in BOUNDARY.split(request["text"])]
    for width in (5, 4, 3, 2, 1):
        for index, words in enumerate(segments):
            for start in range(len(words) - width + 1):
                span = {(index, offset) for offset in range(start, start + width)}
                if used & span:
                    continue
                phrase = " ".join(words[start:start + width])
                if phrase in entries:
                    found.append((phrase, entries[phrase]))
                    used.update(span)
                    if len(found) == 3:
                        return found
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("supplier", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--official", type=Path, action="append", required=True)
    args = parser.parse_args()
    model = build(args.supplier, args.official)
    with args.output.open("w", encoding="utf-8") as stream:
        json.dump(model, stream, ensure_ascii=False, sort_keys=True)
    print({direction: len(terms) for direction, terms in model.items()})
    print(Counter(entry["authority"] for entries in model.values() for entry in entries.values()))


if __name__ == "__main__":
    main()
