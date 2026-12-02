"""Build a terminology curriculum from the openly accessible ETIM Belgium edition."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import re
from zipfile import ZipFile

from defusedxml.ElementTree import parse

LANGS = {"EN": "en", "fr-BE": "fr", "nl-BE": "nl"}


def translations(item, ns):
    result = {}
    for entry in item.findall("x:Translations/x:Translation", ns):
        key = LANGS.get(entry.get("language"))
        text = " ".join((entry.findtext("x:Description", default="", namespaces=ns)).split())
        if key is not None and 4 <= len(text) <= 150:
            result[key] = text
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--per-family", type=int, default=36)
    args = cli.parse_args()
    with ZipFile(args.archive) as archive:
        member, = [item for item in archive.infolist() if item.filename.endswith(".xml")]
        with archive.open(member) as stream:
            root = parse(stream).getroot()
    ns = {"x": root.tag.split("}")[0][1:]}
    headings = {item.findtext("x:Code", namespaces=ns): translations(item, ns)
                for item in root.findall("x:Groups/x:Group", ns)}
    candidates = []
    for item in root.findall("x:Classes/x:Class", ns):
        code = item.findtext("x:Code", namespaces=ns)
        parent = item.findtext("x:GroupCode", namespaces=ns)
        labels = translations(item, ns)
        if not code or not parent or len(labels) != len(LANGS):
            continue
        if len({re.sub(r"\W+", "", text.casefold()) for text in labels.values()}) != len(LANGS):
            continue
        candidates.append((code, parent, labels))
    args.out.mkdir(parents=True, exist_ok=True)
    samples, families = Counter(), Counter()
    seen = set()
    outputs = {split: [] for split in ("train", "development", "confirmation")}
    for code, parent, labels in sorted(candidates, key=lambda row: sha256(row[0].encode()).digest()):
        if families[parent] >= args.per_family:
            continue
        normalized = {(language, re.sub(r"\W+", "", text.casefold())) for language, text in labels.items()}
        if not seen.isdisjoint(normalized):
            continue
        bucket = int(sha256(parent.encode()).hexdigest()[:8], 16) % 10
        split = "confirmation" if bucket == 0 else "development" if bucket == 1 else "train"
        limit = {"train": args.per_family, "development": 4, "confirmation": 4}[split]
        if families[parent] >= limit:
            continue
        families[parent] += 1
        samples[split] += 1
        seen.update(normalized)
        scope = headings.get(parent, {}).get("en", "Technical products")
        for source, target in (("nl", "fr"), ("nl", "en"), ("en", "fr")):
            outputs[split].append({"group": f"etim-{parent}-{code}", "context": f"Product terminology: {scope}",
                "sourcelanguage": source, "targetlanguage": target, "text": labels[source],
                "reference": labels[target]})
    for split, batch in outputs.items():
        with (args.out / f"etim-{split}.tsv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, delimiter="\t", lineterminator="\n",
                fieldnames=("group", "context", "sourcelanguage", "targetlanguage", "text", "reference"))
            writer.writeheader()
            writer.writerows(batch)
    print("Parallel classes", dict(samples), "ETIM families", len(families), flush=True)


if __name__ == "__main__":
    main()
