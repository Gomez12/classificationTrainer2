"""Find supplier identifiers associated with an already frozen source panel."""

import argparse
import csv
from pathlib import Path
import re

from align_terms import INPUT, SOURCES, stream


def xml_suppliers(export, ids):
    pattern = re.compile(
        rb'<ArticleGroup\s+[^>]*\bid="(' + b"|".join(sorted(ids)) +
        rb')"[^>]*>(?:(?!<ArticleGroup\s|</ArticleGroup>).){0,2400}?'
        rb'<Supplier\s+[^>]*\bid="(\d+)"[^>]*\bgln="(\d+)"',
        re.DOTALL,
    )
    found = set()
    with stream(export) as source:
        previous = b""
        while chunk := source.read(4 * 1024**2):
            data = previous + chunk
            found.update(pattern.findall(data))
            previous = data[-4096:]
    return found


def bär_suppliers(ids):
    matching = [path for path in INPUT.glob("B*r.txt")]
    if len(matching) != 1:
        raise ValueError("Expected one local Bär export")
    with matching[0].open("rb") as stream:
        for line in stream:
            group, supplier, *_ = line.split(b"\t", 2)
            if group in ids:
                yield group, b"", supplier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.panel.open(encoding="utf-8", newline="") as source:
        ids = {row["group"].rsplit("-", 1)[-1].encode() for row in csv.DictReader(source, delimiter="\t")}
    found = set(bär_suppliers(ids))
    for export in SOURCES.values():
        found.update(xml_suppliers(export, ids))
    covered = {group for group, _, supplier in found if supplier}
    if ids - covered:
        print("Group IDs with no supplier match:", sorted(ids - covered))
    with args.output.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination, delimiter="\t", lineterminator="\n")
        writer.writerow(("group", "supplier", "gln"))
        writer.writerows(tuple(value.decode() for value in row) for row in sorted(found))


if __name__ == "__main__":
    main()
