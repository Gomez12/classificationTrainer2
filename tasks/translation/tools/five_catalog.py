"""Screen supplier title pairs for matching explicit product facts."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import re
from pathlib import Path

FACTS = (
    (r"rvs|roestvast|roestvrij|a[24]|aisi", r"stainless|a[24]|aisi", r"inox|inoxydable|a[24]|aisi"),
    (r"verzinkt|verz", r"galvanized|galvanised|zinc", r"galvanis\w*|zingu\w*"),
    (r"thermisch", r"hot[- ]dip", r"chaud"),
    (r"gefosfateerd|fosfaat", r"phosphat\w*", r"phosphat\w*"),
    (r"moer\w*", r"nuts?", r"[ée]crous?"),
    (r"(?:sluit|carrosserie|onderleg)ring\w*", r"washers?", r"rondelles?"),
    (r"boorschroef\w*|zelfborend", r"self[- ]?drill\w*", r"auto[- ]?(?:perceur|foreur|perçante)\w*"),
    (r"tellerkop|flens", r"flange\w*", r"embase|bride"),
    (r"platverzonken|verzonken", r"countersunk", r"frais[ée]\w*"),
    (r"geel", r"yellow", r"jaune"),
    (r"rood", r"red", r"rouge"),
    (r"zwart", r"black", r"noir\w*"),
    (r"wit", r"white", r"blanc\w*"),
    (r"blauw", r"blue", r"bleu\w*"),
    (r"groen", r"green", r"vert\w*"),
    (r"bruin", r"brown", r"brun\w*"),
)
SUBJECTS = (
    (r"schroef\w*|schroeven|tapbout\w*", r"screws?", r"vis"),
    (r"bouten?|keilbout\w*|flensbout\w*|slotbout\w*", r"bolts?", r"boulons?|vis"),
    (r"nagel\w*|spijker\w*", r"nails?", r"clous?"),
    (r"ringen?|sluitring\w*|carrosseriering\w*", r"washers?", r"rondelles?"),
    (r"moer\w*|borgmoer\w*", r"nuts?", r"[ée]crous?"),
    (r"plug\w*|anker\w*|betonanker\w*|doorsteekanker\w*", r"anchors?|plugs?", r"chevilles?|ancrages?"),
    (r"beugel\w*|u-beugel\w*", r"brackets?|u-bolts?", r"[ée]triers?|supports?"),
)
LANGUAGE_INDEX = {"nl": 0, "en": 1, "fr": 2}


def numbers(text):
    return [item.replace(",", ".") for item in re.findall(r"\d+(?:[.,]\d+)?", text)]


def has(text, expression):
    return bool(re.search(rf"\b(?:{expression})\b", text, re.I))


def family(text):
    return " ".join(re.findall(r"[^\W\d_]{3,}", text.casefold()))


def matches(row):
    source, target = row["source"], row["target"]
    if not (15 <= len(source) <= 180 and 15 <= len(target) <= 200):
        return False
    if target.startswith("[") or len(set(target.casefold().split())) < 4:
        return False
    if numbers(source) != numbers(target):
        return False
    language = LANGUAGE_INDEX[row["sourcelanguage"]]
    if not any(has(source, subject[language]) and has(target, subject[2]) for subject in SUBJECTS):
        return False
    return all(has(source, fact[language]) == has(target, fact[2]) for fact in FACTS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alignment", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=160)
    args = parser.parse_args()
    with args.alignment.open(encoding="utf-8", newline="") as stream:
        eligible = sorted((row for row in csv.DictReader(stream, delimiter="\t") if matches(row)),
                          key=lambda row: sha256(row["gtin"].encode()).digest())
    distinct = set()
    counts = Counter()
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, delimiter="\t", lineterminator="\n",
            fieldnames=("group", "context", "sourcelanguage", "targetlanguage", "text", "reference"))
        writer.writeheader()
        for row in eligible:
            pair = (row["sourcelanguage"], family(row["source"]), family(row["target"]))
            if pair in distinct or counts[pair[0]] >= args.limit:
                continue
            distinct.add(pair)
            counts[pair[0]] += 1
            writer.writerow({"group": f"five-catalog-{row['gtin']}", "context": "Supplier fastener catalogue",
                             "sourcelanguage": row["sourcelanguage"], "targetlanguage": row["targetlanguage"],
                             "text": row["source"], "reference": row["target"]})
    print("Filtered aligned titles", dict(counts), flush=True)


if __name__ == "__main__":
    main()
