"""Join Dutch catalog text fields to exported English and French product groups."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import re
from zipfile import ZipFile

from align_terms import INPUT, SOURCES, stream
from five_group import START, CUT, clean

SUPPLIER = re.compile(rb'<Supplier\s[^>]*\bid="(\d+)"[^>]*\bgln="(\d+)"')
HEADER = re.compile(rb"<(Header|Footer)>([^<]*)</\1>")
DUTCH_EXPORT = "Dump-dutch-webshop.txt"


def catalog_groups(language):
    result = {}
    pending = b""
    with stream(SOURCES[language]) as file:
        while chunk := file.read(1024**2):
            content = pending + chunk
            groups = list(START.finditer(content))
            for index, group in enumerate(groups):
                end = groups[index + 1].start() if index + 1 < len(groups) else len(content)
                fragment = content[group.end():min(end, group.end() + 32768)]
                cut = CUT.search(fragment)
                if not cut and index + 1 == len(groups) and len(fragment) < 32768:
                    pending = content[group.start():]
                    break
                header = fragment[:cut.start()] if cut else fragment
                supplier = SUPPLIER.search(header)
                if supplier and supplier[2] != b"0":
                    entries = {
                        field[1].decode(): text for field in HEADER.finditer(header)
                        if 50 <= len(text := clean(field[2])) <= 950
                    }
                    if entries:
                        result.setdefault((group["id"], supplier[2]), (supplier[1], entries))
            else:
                pending = content[-160:]
    return result


def dutch_pairs(tables):
    keys = set().union(*(table.keys() for table in tables.values()))
    eligible = defaultdict(Counter)
    with ZipFile(INPUT / f"{DUTCH_EXPORT}.zip") as zip_file, zip_file.open(DUTCH_EXPORT) as source:
        header = next(source).rstrip(b"\r\n").split(b"\t")
        index = {name: header.index(f"Specification{name}".encode()) for name in ("Header", "Footer")}
        for line in source:
            values = line.split(b"\t", max(index.values()) + 1)
            if len(values) <= max(index.values()):
                continue
            key = (values[0], values[1])
            if key not in keys:
                continue
            for name, offset in index.items():
                text = clean(values[offset])
                if 50 <= len(text) <= 950:
                    eligible[key, name][text] += 1
    for lang, table in tables.items():
        seen = set()
        for (group, gln), (supplier, fields) in sorted(table.items()):
            for name, reference in fields.items():
                matches = eligible[(group, gln), name]
                for text, _ in matches.most_common(3):
                    pair = (text.casefold(), reference.casefold())
                    if pair[0] != pair[1] and pair not in seen:
                        seen.add(pair)
                        yield (group.decode(), supplier.decode(), "nl", lang, text, reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tables = {language: catalog_groups(language) for language in ("en", "fr")}
    counts = Counter()
    with args.output.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination, delimiter="\t", lineterminator="\n")
        writer.writerow(("group", "supplier", "sourcelanguage", "targetlanguage", "text", "reference"))
        for row in dutch_pairs(tables):
            writer.writerow(row)
            counts[row[3]] += 1
    print({lang: len(groups) for lang, groups in tables.items()}, dict(counts))


if __name__ == "__main__":
    main()
