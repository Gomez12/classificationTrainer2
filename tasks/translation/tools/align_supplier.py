"""Sample verified product identifiers across language exports for Teacher review."""

import argparse
import csv
from itertools import combinations
import re
import sys
from xml.etree.ElementTree import ParseError

from defusedxml.ElementTree import fromstring

from align_terms import SOURCES, stream

ARTICLE = re.compile(rb"<Article\s[^>]*>.*?</Article>", re.DOTALL)


def sample(name, byte_limit):
    rows = {}
    pending = b""
    skipped = 0
    with stream(name) as source:
        remaining = byte_limit
        while remaining:
            chunk = source.read(min(1024**2, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            pending += chunk
            for match in ARTICLE.finditer(pending):
                try:
                    article = fromstring(match[0])
                except ParseError:
                    skipped += 1
                    continue
                key = (article.findtext("ArticleGtin") or "").strip()
                text = " ".join((article.findtext("Description") or "").split())
                if re.fullmatch(r"[0-9]{13,14}", key) and 12 <= len(text) <= 320:
                    rows.setdefault(key, text)
            # Keep only a possibly incomplete article or a split opening tag.
            start = pending.rfind(b"<Article ")
            end = pending.rfind(b"</Article>")
            pending = pending[start:] if start > end and len(pending) - start < 2 * 1024**2 else pending[-12:]
    print(f"Skipped malformed records in {name}: {skipped}", file=sys.stderr)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mib", type=int, default=128)
    args = parser.parse_args()
    tables = {lang: sample(path, args.mib * 1024**2) for lang, path in SOURCES.items()}
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(("gtin", "sourcelanguage", "targetlanguage", "source", "target"))
    totals = {}
    for source, target in combinations(tables, 2):
        shared = set(tables[source]) & set(tables[target])
        distinct = 0
        for key in sorted(shared):
            first, second = tables[source][key], tables[target][key]
            if first.casefold() != second.casefold():
                writer.writerow((key, source, target, first, second))
                distinct += 1
        totals[f"{source}-{target}"] = {"shared": len(shared), "different_label": distinct}
    print("Sampled per language:", {lang: len(rows) for lang, rows in tables.items()}, file=sys.stderr)
    print("Matched pair counts:", totals, file=sys.stderr)


if __name__ == "__main__":
    main()
