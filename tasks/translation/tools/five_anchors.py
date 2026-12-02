"""Find native parallel sentences with the same approved terminology in both languages."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
from pathlib import Path
import re

LANGS = ("nl", "fr", "en", "de")


def load(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def tokens(text):
    return re.findall(r"[^\W_]+", text.casefold())


def lexicon(path):
    indices = {lang: defaultdict(list) for lang in LANGS}
    glossary = {}
    for row in load(path):
        key = row["group"]
        glossary[key] = row
        for lang in LANGS:
            phrase = tuple(tokens(row[lang]))
            if 2 <= len(phrase) <= 6 and len("".join(phrase)) >= 10:
                indices[lang][phrase[0]].append((phrase, key))
    return glossary, indices


def matched(text, terms):
    words = tokens(text)
    found = set()
    for index, word in enumerate(words):
        for term, key in terms.get(word, ()):
            if tuple(words[index:index + len(term)]) == term:
                found.add(key)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("terminology", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("parallel", type=Path, nargs="+")
    args = parser.parse_args()
    glossary, indices = lexicon(args.terminology)
    counts = Counter()
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, delimiter="\t", lineterminator="\n",
            fieldnames=("group", "context", "sourcelanguage", "targetlanguage", "text", "reference"))
        writer.writeheader()
        for path in args.parallel:
            for row in load(path):
                locations = {lang: matched(row[lang], indices[lang]) for lang in LANGS}
                for source, target in combinations(LANGS, 2):
                    common = locations[source] & locations[target]
                    if not common:
                        continue
                    key = max(common, key=lambda k: (len(glossary[k][source]) + len(glossary[k][target]), k))
                    if counts[key] >= 24:
                        continue
                    term = glossary[key]
                    where = row["context"] + f' Technical equivalents: {source} "{term[source]}"; {target} "{term[target]}".'
                    writer.writerow({"group": row["group"], "sourcelanguage": source, "targetlanguage": target,
                                     "text": row[source], "reference": row[target], "context": where})
                    counts[key] += 1
    print(f"{sum(counts.values())} aligned cue rows across {len(counts)} preferred concepts.", flush=True)


if __name__ == "__main__":
    main()
