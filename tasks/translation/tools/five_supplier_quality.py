"""Remove clear truncation and decoding defects from screened supplier pairs."""

import argparse
from collections import Counter
import csv
from itertools import chain
from pathlib import Path
import re

from five_supplier_screen import records


OPEN = {"(": ")", "[": "]", "{": "}"}
CLOSE = set(OPEN.values())
ENTITY = re.compile(r"&(?:#\w+|[a-z]{2,12});", re.IGNORECASE)
IDENTIFIER = re.compile(r"(?<!\w)[A-Z]{2,}[- ]?\d+[A-Z0-9-]*(?!\w)")


def contains_unbalanced_brackets(text):
    expected = []
    for character in text:
        if character in OPEN:
            expected.append(OPEN[character])
        if character in CLOSE and (not expected or expected.pop() != character):
            return True
    return bool(expected)


def defects(row):
    text, reference = row["text"], row["reference"]
    if any("�" in part or ENTITY.search(part) for part in (text, reference)):
        yield "encoding"
    if any(contains_unbalanced_brackets(part) for part in (text, reference)):
        yield "unbalanced brackets"
    if not 0.77 <= len(text) / len(reference) <= 1.30:
        yield "length ratio"
    identifiers = [Counter(value.replace(" ", "") for value in IDENTIFIER.findall(part))
                   for part in (text, reference)]
    if identifiers[0] != identifiers[1]:
        yield "literal identifier difference"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = iter(records(args.source))
    first = next(rows)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        output = csv.DictWriter(stream, fieldnames=list(first), delimiter="\t", lineterminator="\n")
        output.writeheader()
        reasons = Counter()
        selected = 0
        groups, suppliers = set(), set()
        for row in chain((first,), rows):
            problems = list(defects(row))
            if problems:
                reasons.update(problems)
                continue
            output.writerow(row)
            groups.add(row["group"])
            suppliers.add(row["supplier"])
            selected += 1
    print(f"{selected} selected pairs, {len(groups)} groups, {len(suppliers)} suppliers")
    print(dict(reasons))


if __name__ == "__main__":
    main()
