"""Choose a diverse supplier pool from screened product-group pairs."""

import argparse
from collections import Counter, defaultdict, deque
import csv
import html
from pathlib import Path
import re

from five_supplier_screen import normalize, records


def cleaned(text):
    text = html.unescape(html.unescape(text))
    return " ".join(re.sub(r"<[a-zA-Z/][^<>]*>", " ", text).split())


def shingles(text):
    tokens = normalize(text).split()
    return set(zip(tokens, tokens[1:], tokens[2:])) or set(tokens)


def distinct(rows):
    retained = []
    for row in rows:
        text = cleaned(row["text"])
        reference = cleaned(row["reference"])
        source, target = shingles(text), shingles(reference)
        if not source or not target:
            continue
        if any(
            len(source & previous_source) / len(source | previous_source) >= 0.84
            and len(target & previous_target) / len(target | previous_target) >= 0.84
            for previous_source, previous_target in retained
        ):
            continue
        retained.append((source, target))
        yield {**row, "text": text, "reference": reference}


def mixed_rows(rows, direction_limit):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        direction = row["sourcelanguage"], row["targetlanguage"]
        groups[direction][row["supplier"]].append(row)
    for vendors in groups.values():
        queue = deque(iter(distinct(rows)) for rows in vendors.values())
        emitted = 0
        while queue and emitted < direction_limit:
            supplier = queue.popleft()
            row = next(supplier, None)
            if row is not None:
                yield row
                emitted += 1
                queue.append(supplier)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screened", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--direction-limit", type=int, default=3000)
    opts = parser.parse_args()
    selected = list(mixed_rows(records(opts.screened), opts.direction_limit))
    with opts.output.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(selected[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(selected)
    print("Groups", len({row["group"] for row in selected}))
    print("Suppliers", len({row["supplier"] for row in selected}))
    print("Directions", dict(Counter(
        f'{row["sourcelanguage"]}-{row["targetlanguage"]}' for row in selected
    )))


if __name__ == "__main__":
    main()
