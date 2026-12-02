"""Sample four-language parallel text by independent document or terminology family."""

import argparse
from collections import defaultdict, deque
import csv
from pathlib import Path
from random import Random

from five_supplier_screen import records


LANGUAGES = ("nl", "en", "fr", "de")
PAIRINGS = (
    (("nl", "fr"), ("en", "de")),
    (("nl", "en"), ("fr", "de")),
    (("nl", "de"), ("en", "fr")),
)


def sample_groupwise(path, amount, family_prefix, max_chars):
    by_family = defaultdict(list)
    for row in records(path):
        if max(len(row[lang]) for lang in LANGUAGES) <= max_chars:
            family = "-".join(row["group"].split("-")[:family_prefix]) if family_prefix else row["group"]
            by_family[family].append(row)
    random = Random(31)
    families = list(by_family)
    random.shuffle(families)
    queues = deque()
    for family in families:
        rows = by_family[family]
        random.shuffle(rows)
        queues.append(iter(rows))
    for _ in range(amount):
        row = None
        while queues and row is None:
            current = queues.popleft()
            row = next(current, None)
            if row is not None:
                queues.append(current)
        if row is None:
            return
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--amount", type=int, required=True)
    parser.add_argument("--family-prefix", type=int, default=0)
    parser.add_argument("--max-chars", type=int, default=650)
    directions = parser.add_mutually_exclusive_group()
    directions.add_argument("--german-directions", action="store_true")
    directions.add_argument("--rotating-pairs", action="store_true")
    opts = parser.parse_args()
    selection = list(sample_groupwise(opts.source, opts.amount, opts.family_prefix, opts.max_chars))
    with opts.output.open("w", encoding="utf-8", newline="") as stream:
        if opts.german_directions or opts.rotating_pairs:
            output = csv.writer(stream, delimiter="\t", lineterminator="\n")
            output.writerow(("group", "context", "sourcelanguage", "targetlanguage", "text", "reference"))
            german = tuple((lang, "de") for lang in LANGUAGES if lang != "de")
            for index, row in enumerate(selection):
                pairs = german if opts.german_directions else PAIRINGS[index % len(PAIRINGS)]
                for first, second in pairs:
                    output.writerow((row["group"], row["context"], first, second, row[first], row[second]))
        else:
            output = csv.DictWriter(stream, fieldnames=list(selection[0]), delimiter="\t", lineterminator="\n")
            output.writeheader()
            output.writerows(selection)
    print(f"Selected {len(selection)} units from {len({row['group'] for row in selection})} groups")


if __name__ == "__main__":
    main()
