"""Select official four-language procurement terminology by technical family."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import re

from defusedxml.ElementTree import iterparse

LANGS = ("nl", "fr", "en", "de")
TECHNICAL = {"14", "19", "24", "31", "32", "34", "35", "38", "39", "42", "43", "44", "45", "50"}


def key(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def entries(path):
    for _, item in iterparse(path, events=("end",), forbid_external=True, forbid_entities=True):
        if item.tag != "CPV":
            continue
        code = item.get("CODE", "")
        labels = {text.get("LANG", "").lower(): " ".join("".join(text.itertext()).split())
                  for text in item.findall("TEXT")}
        item.clear()
        if code[:2] in TECHNICAL and all(5 <= len(labels.get(lang, "")) <= 170 for lang in LANGS):
            yield code, {lang: labels[lang] for lang in LANGS}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    catalogue = dict(entries(args.file))
    headings = {code[:3]: labels["en"] for code, labels in catalogue.items() if code[3:8] == "00000"}
    splits = {part: [] for part in ("train", "development", "confirmation")}
    families = Counter()
    seen = set()
    for code in sorted(catalogue, key=lambda item: sha256(item.encode()).digest()):
        family = code[:4]
        labels = catalogue[code]
        normalized = {(lang, key(text)) for lang, text in labels.items()}
        if not seen.isdisjoint(normalized):
            continue
        bucket = int(sha256(family.encode()).hexdigest()[:8], 16) % 10
        split = "confirmation" if bucket == 0 else "development" if bucket == 1 else "train"
        if families[family] >= (32 if split == "train" else 2):
            continue
        if len({name for _, name in normalized}) < 3:
            continue
        families[family] += 1
        seen.update(normalized)
        splits[split].append({"group": f"cpv-{family}-{code}",
                              "context": f"Industrial product terminology: {headings.get(code[:3], 'technical procurement')}",
                              **labels})
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with (args.out / f"cpv-{name}.tsv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, delimiter="\t", lineterminator="\n",
                                    fieldnames=("group", "context", *LANGS))
            writer.writeheader()
            writer.writerows(rows)
    print("CPV segments", {name: len(rows) for name, rows in splits.items()}, "families", len(families))


if __name__ == "__main__":
    main()
