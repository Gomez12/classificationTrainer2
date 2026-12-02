"""Extract four-way technical translation units from an attributed DGT archive."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
from hashlib import sha256
from pathlib import Path
import re
from zipfile import ZipFile

from defusedxml.ElementTree import iterparse

LANGS = ("nl", "fr", "en", "de")
LANG_ATTRIBUTE = "{http://www.w3.org/XML/1998/namespace}lang"
TOPIC = re.compile(r"\b(?:equipment|device|machinery|machine|valve|pressure|steel|metal|welding|tool|motor|engine|"
                   r"cable|electrical|voltage|fasteners?|installation|assembly|inspection|repair|maintenance|"
                   r"temperature|materials?|pipes?|components?|load|tank)\b", re.I)
BOILERPLATE = re.compile(r"\b(?:European Parliament|delegated regulation|OJ L|the Commission|"
                         r"the Member States|pursuant to Article|European Union)\b", re.I)


def units(stream):
    for _, item in iterparse(stream, events=("end",), forbid_entities=True, forbid_external=True):
        if item.tag != "tu":
            continue
        variants = {}
        for variant in item.findall("tuv"):
            name = variant.get(LANG_ATTRIBUTE, variant.get("lang", "")).lower()[:2]
            text = variant.find("seg")
            if name in LANGS and text is not None:
                variants[name] = " ".join("".join(text.itertext()).split())
        item.clear()
        if all(language in variants for language in LANGS):
            yield variants


def text_key(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def suitable(row):
    texts = list(row.values())
    if not (TOPIC.search(row["en"]) and not BOILERPLATE.search(row["en"])):
        return False
    lengths = [len(text.split()) for text in texts]
    if min(lengths) < 6 or max(lengths) > 50 or max(lengths) > 2.4 * min(lengths):
        return False
    return len(set(map(text_key, texts))) == 4 and all(len(text) <= 330 for text in texts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--also", type=Path, action="append", default=[])
    parser.add_argument("--train", type=int, default=800)
    parser.add_argument("--per-document", type=int, default=8)
    args = parser.parse_args()
    limits = {"train": args.train, "development": 16, "confirmation": 32}
    units_by_split = defaultdict(list)
    documents = {}
    seen = set()
    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output / f"dgt-{split}.tsv").exists() for split in limits):
        raise ValueError("Use an empty output directory")
    with ExitStack() as stack:
        archives = [stack.enter_context(ZipFile(path)) for path in (args.archive, *args.also)]
        members = {}
        for archive in archives:
            for entry in archive.infolist():
                if entry.filename.lower().endswith(".tmx"):
                    members.setdefault(Path(entry.filename).stem, (archive, entry))
        for doc in sorted(members, key=lambda value: sha256(value.encode()).digest()):
            bucket = int(sha256(doc.encode()).hexdigest()[:8], 16) % 10
            split = "confirmation" if bucket == 0 else "development" if bucket == 1 else "train"
            remaining = limits[split] - len(units_by_split[split])
            if not remaining:
                continue
            archive, entry = members[doc]
            count = 0
            with archive.open(entry) as stream:
                for row in units(stream):
                    keys = {(language, text_key(row[language])) for language in LANGS}
                    if suitable(row) and seen.isdisjoint(keys):
                        seen.update(keys)
                        units_by_split[split].append({"group": f"dgt-{doc}",
                                                     "context": "Technical European documentation", **row})
                        count += 1
                    if count >= min(args.per_document, remaining):
                        break
            if count:
                documents[doc] = split
    for split, retained in units_by_split.items():
        with (args.output / f"dgt-{split}.tsv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("group", "context", *LANGS), delimiter="\t")
            writer.writeheader()
            writer.writerows(retained)
    counter = {split: len(retained) for split, retained in units_by_split.items()}
    print(dict(counter), Counter(documents.values()), flush=True)


if __name__ == "__main__":
    main()
