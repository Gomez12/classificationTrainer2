"""Add verified catalog category names as context for known supplier pairs."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import re

from align_terms import SOURCES, labels, stream
from five_group import START
from five_supplier_screen import records


CLASSIFICATIONS = re.compile(rb"<Classifications>(.{0,2400}?)</Classifications>", re.DOTALL)
CLASSIFICATION_ID = re.compile(rb'<Classification\s[^>]*\bid="(\d+)"')
STATE = re.compile(rb"<States>\s*<Classification>([^<]+)</Classification>")


def category_ids(export, selected):
    found = {}
    pending = b""
    with stream(export) as source:
        while chunk := source.read(1024**2):
            content = pending + chunk
            limit = len(content) - 8192
            for group in START.finditer(content):
                key = group["id"]
                if group.start() >= limit or key not in selected:
                    continue
                fragment = content[group.end():group.end() + 8192]
                next_group = START.search(fragment)
                if next_group:
                    fragment = fragment[:next_group.start()]
                states = STATE.search(fragment)
                classes = CLASSIFICATIONS.search(fragment)
                if classes and states and states[1] == b"Classified":
                    found[key] = [item.decode() for item in CLASSIFICATION_ID.findall(classes[1])]
            pending = content[-8192:]
        for group in START.finditer(pending):
            if group["id"] not in selected:
                continue
            fragment = pending[group.end():]
            states = STATE.search(fragment)
            classes = CLASSIFICATIONS.search(fragment)
            if classes and states and states[1] == b"Classified":
                found[group["id"]] = [item.decode() for item in CLASSIFICATION_ID.findall(classes[1])]
    return found


def parents(ids, names):
    result = []
    for category in ids:
        record = names.get(category)
        if record is None or record[2] < 3:
            continue
        name, parent, depth = record
        if depth == 4 and parent in names:
            name = names[parent][0]
        if 4 <= len(name) <= 100 and re.search(r"[^\W\d]", name) and name not in result:
            result.append(name)
    return result[:3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pairs = list(records(args.pairs))
    known = {row["group"].rsplit("-", 1)[-1].encode() for row in pairs}
    names = labels(SOURCES["en"])
    categories = category_ids(SOURCES["en"], known)
    for group, values in category_ids(SOURCES["fr"], known - categories.keys()).items():
        categories.setdefault(group, values)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        coverage = Counter()
        for row in pairs:
            group = row["group"].rsplit("-", 1)[-1].encode()
            terms = parents(categories.get(group, ()), names)
            if terms:
                row["context"] = f'Industrial product catalog for {" / ".join(terms)}'
                coverage.update(terms)
            writer.writerow(row)
    print("Rows with classified product context:", sum(
        row["context"] != "Industrial product catalog" for row in pairs))
    print("Category names:", len(coverage))


if __name__ == "__main__":
    main()
