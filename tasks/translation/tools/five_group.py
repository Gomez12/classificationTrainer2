"""Extract and align top-level supplier passages by stable product group ID."""

import argparse
from collections import Counter
import csv
import html
from itertools import combinations
import re
import sys

from align_terms import SOURCES, stream

START = re.compile(rb'<ArticleGroup\s+[^>]*\bid="(?P<id>\d+)"[^>]*>')
FIELD = re.compile(rb"<(?:Header|Footer)>([^<]*)</(?:Header|Footer)>")
SUPPLIER = re.compile(rb'<Supplier\s+[^>]*\bid="(\d+)"')
CUT = re.compile(rb"<Article\s|</ArticleGroup>|<ArticleGroup\s")


def clean(value):
    text = html.unescape(value.decode("utf-8", errors="replace"))
    return " ".join(re.sub(r"<[^>]*>", " ", text).split())


def fields(fragment):
    end = CUT.search(fragment)
    header = fragment[:end.start()] if end else fragment
    vendor = SUPPLIER.search(header)
    original = next((text for match in FIELD.finditer(header)
                     if 50 <= len(text := clean(match[1])) <= 950), "")
    return (vendor[1].decode() if vendor else "", original)


def groups(name, byte_limit):
    result = {}
    size = 0
    pending = b""
    with stream(name) as source:
        while size < byte_limit:
            chunk = source.read(min(1024**2, byte_limit - size))
            if not chunk:
                break
            size += len(chunk)
            content = pending + chunk
            matches = list(START.finditer(content))
            for index, match in enumerate(matches):
                stop = matches[index + 1].start() if index + 1 < len(matches) else len(content)
                # Defer a header that straddles the chunk boundary.
                fragment = content[match.end():min(stop, match.end() + 32768)]
                if index + 1 == len(matches) and len(fragment) < 32768 and not CUT.search(fragment):
                    pending = content[match.start():]
                    break
                vendor, text = fields(fragment)
                if vendor and text:
                    result.setdefault(match["id"].decode(), (vendor, text))
            else:
                pending = content[-160:]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mib", type=int, default=768)
    opts = parser.parse_args()
    collected = {language: groups(name, opts.mib * 1024**2) for language, name in SOURCES.items()}
    print("Source group counts", {key: len(rows) for key, rows in collected.items()}, file=sys.stderr)
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(("group", "supplier", "sourcelanguage", "targetlanguage", "text", "reference"))
    stats = Counter()
    seen = set()
    for source, target in combinations(collected, 2):
        first, second = collected[source], collected[target]
        for group in sorted(first.keys() & second.keys()):
            supplier, source_text = first[group]
            other, target_text = second[group]
            identity = (source, target, source_text.casefold(), target_text.casefold())
            if supplier == other and source_text.casefold() != target_text.casefold() and identity not in seen:
                seen.add(identity)
                writer.writerow((group, supplier, source, target, source_text, target_text))
                stats[f"{source}-{target}"] += 1
    print("Matching passage candidates", stats, file=sys.stderr)


if __name__ == "__main__":
    main()
