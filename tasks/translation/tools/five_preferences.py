"""Prepare near-miss responses for translation fidelity experiments."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import combinations, permutations
from pathlib import Path
import re

from five_supplier_screen import records


LANGUAGES = ("nl", "fr", "en", "de")
QUANTITY = re.compile(r"(?<![\w.,*/+−–—-])([1-9]\d{0,2})\s?(mm|cm|kg|kW|V|N|bar)(?![\w²³])")
MEASURE = re.compile(r"\d+(?:[.,]\d+)?\s?(mm|cm|kg|kW|V|N|bar)(?![\w²³])")
FIELDS = ("group", "context", "sourcelanguage", "targetlanguage", "text", "reference", "negative_reference")


def preferences(value, source, target, source_text, positive, negative):
    return {
        "group": value["group"], "context": value["context"],
        "sourcelanguage": source, "targetlanguage": target, "text": source_text,
        "reference": positive, "negative_reference": negative,
    }


def controlled(path):
    families = defaultdict(list)
    for row in records(path):
        families[row["group"]].append(row)
    for variants in families.values():
        if len(variants) != 2:
            raise ValueError("A controlled preference family must have two sibling meanings")
        for row, alternative in permutations(variants, 2):
            for source, target in permutations(LANGUAGES, 2):
                if row[source] != alternative[source] and row[target] != alternative[target]:
                    yield preferences(row, source, target, row[source], row[target], alternative[target])


def senses(path):
    families = defaultdict(list)
    for row in records(path):
        families[row["group"]].append(row)
    for variants in families.values():
        if len(variants) != 2 or variants[0]["source"] != variants[1]["source"] or variants[0]["text"] != variants[1]["text"]:
            raise ValueError("A sense contrast must have identical source text in two contexts")
        for row, alternative in permutations(variants, 2):
            source = row["source"]
            for target in LANGUAGES:
                if source != target and row[target] != alternative[target]:
                    yield preferences(row, source, target, row["text"], row[target], alternative[target])


def quantity_pair(row):
    order = row["sourcelanguage"], row["targetlanguage"]
    variants = row["text"], row["reference"]
    if max(map(len, variants)) > 280 or any(len(MEASURE.findall(text)) != 1 for text in variants):
        return
    positions = []
    for text in variants:
        matches = list(QUANTITY.finditer(text))
        counts = Counter(match.groups() for match in matches)
        positions.append({match.groups(): match for match in matches if counts[match.groups()] == 1})
    common = positions[0].keys() & positions[1].keys()
    if len(common) != 1:
        return
    old, unit = common.pop()
    matching = [part[old, unit] for part in positions]
    number = int(old)
    bumped = str(number + (3 if number < 100 else 7))
    revised = [
        text[:match.start(1)] + bumped + text[match.end(1):]
        for match, text in zip(matching, variants, strict=True)
    ]
    for index, languages in ((0, order), (1, order[::-1])):
        other = 1 - index
        yield preferences(row, *languages, variants[index], variants[other], revised[other])
        yield preferences(row, *languages, revised[index], revised[other], variants[other])


def quantities(path, limit):
    by_vendor = Counter()
    seen = set()
    rows = sorted(records(path), key=lambda row: sha256(row["group"].encode()).digest())
    for row in rows:
        vendor = row["supplier"]
        if row["group"] in seen or by_vendor[vendor] >= 8:
            continue
        pair = list(quantity_pair(row))
        if pair:
            yield from pair
            by_vendor[vendor] += 1
            seen.add(row["group"])
            if len(seen) >= limit:
                return


def formal_quantities(path, limit):
    seen = set()
    for row in records(path):
        if row["group"] in seen:
            continue
        pairs = []
        for source, target in combinations(LANGUAGES, 2):
            pairs.extend(quantity_pair({
                "group": row["group"], "context": row["context"], "sourcelanguage": source,
                "targetlanguage": target, "text": row[source], "reference": row[target],
            }))
        if len(pairs) == 24:
            yield from pairs
            seen.add(row["group"])
            if len(seen) >= limit:
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contrasts", type=Path)
    parser.add_argument("supplier", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--quantity-groups", type=int, default=400)
    parser.add_argument("--formal", type=Path, required=True)
    parser.add_argument("--senses", type=Path)
    args = parser.parse_args()
    stages = {
        "Teacher-authored near meanings": controlled(args.contrasts),
        "Synthetic dimension alternatives from supplier pairs": quantities(args.supplier, args.quantity_groups),
        "Synthetic dimension alternatives from four-language formal text": formal_quantities(args.formal, 72),
    }
    if args.senses:
        stages["Context-dependent senses"] = senses(args.senses)
    with args.output.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for stage, rows in stages.items():
            data = list(rows)
            writer.writerows(data)
            print(stage, len(data), len({row["group"] for row in data}), flush=True)


if __name__ == "__main__":
    main()
