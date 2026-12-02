"""Provide conservative context hints from a reviewed multilingual lexicon."""

import csv
import re


LANGUAGES = ("nl", "fr", "en", "de")
SUFFIXES = {
    "nl": r"(?:en|s)?",
    "fr": r"(?:s)?",
    "en": r"(?:s|es)?",
    "de": r"(?:n|en|e|er|s)?",
}


def load_terms(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    terms = {}
    for language in LANGUAGES:
        entries = sorted(rows, key=lambda row: len(row[language]), reverse=True)
        terms[language] = [
            (re.compile(rf"(?<!\w){re.escape(row[language])}{SUFFIXES[language]}(?!\w)", re.I), row)
            for row in entries
        ]
    return terms


def with_terms(request, terms):
    """Add applicable full-term equivalents while preserving the original source."""
    source = request["sourcelanguage"]
    target = request["targetlanguage"]
    spans, hints = [], []
    for expression, row in terms[source]:
        match = expression.search(request["text"])
        if not match:
            continue
        start, end = match.span()
        if any(start < right and left < end for left, right in spans):
            continue
        spans.append((start, end))
        hints.append(f'{match.group(0)} → {row[target]}')
        if len(hints) == 3:
            break
    if not hints:
        return request
    hint = "Suggested technical terminology where applicable: " + " | ".join(hints) + "."
    return {**request, "context": " ".join(part for part in (request["context"], hint) if part)}
