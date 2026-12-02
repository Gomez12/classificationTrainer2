"""Recover sentence-level practice from aligned catalog prose."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import re

from five_supplier_screen import LANGUAGES, learn, normalize, pair_score, records


TERMINATOR = re.compile(r"[.!?](?=\s+[A-ZÀ-ÖØ-Þ])")
ABBREVIATIONS = {"approx", "ca", "etc", "b.v", "gmbh", "d.w.z", "no", "nr", "fig", "env", "resp"}


def sentences(text):
    pieces = []
    start = 0
    for marker in TERMINATOR.finditer(text):
        fragment = text[start:marker.end()].strip()
        words = fragment.rstrip(".!?").rsplit(maxsplit=1)
        if not words:
            continue
        tail = words[-1].casefold()
        if marker[0] == "." and (tail in ABBREVIATIONS or len(tail) == 1):
            continue
        pieces.append(fragment)
        start = marker.end()
    if text[start:].strip():
        pieces.append(text[start:].strip())
    return pieces


def segments(rows, frequency, lexicon):
    seen = set()
    for row in rows:
        source, target = sentences(row["text"]), sentences(row["reference"])
        if len(source) != len(target) or len(source) < 2:
            continue
        candidates = []
        for text, reference in zip(source, target, strict=True):
            if not 36 <= len(text) <= 260 or not 36 <= len(reference) <= 300:
                continue
            normalized = normalize(text), normalize(reference)
            if normalized[0] == normalized[1]:
                continue
            enriched = {**row, "text": text, "reference": reference}
            if (score := pair_score(enriched, frequency, lexicon)) is not None:
                candidates.append((score, normalized, enriched))
        if not candidates:
            continue
        _, normalized, selected = max(candidates, key=lambda row: row[0])
        key = (selected["sourcelanguage"], selected["targetlanguage"], *normalized)
        if key not in seen:
            seen.add(key)
            yield selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lexicon", type=Path, action="append", required=True)
    args = parser.parse_args()
    freq, lexicon = learn(args.lexicon, LANGUAGES)
    source = list(records(args.source))
    counts = Counter()
    groups, suppliers = set(), set()
    with args.output.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(source[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in segments(source, freq, lexicon):
            writer.writerow(row)
            counts[row["sourcelanguage"], row["targetlanguage"]] += 1
            groups.add(row["group"])
            suppliers.add(row["supplier"])
    print(f"{sum(counts.values())} sentence pairs, {len(groups)} groups, {len(suppliers)} suppliers")
    print(dict(counts))


if __name__ == "__main__":
    main()
