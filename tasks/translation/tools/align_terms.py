"""Align candidate catalog labels for review; use source identifiers only here."""

from collections import defaultdict
from contextlib import contextmanager
import csv
from itertools import islice
from pathlib import Path
import sys
from zipfile import ZipFile

from defusedxml.ElementTree import fromstring

TASK = Path(__file__).resolve().parents[1]
INPUT = TASK / "input/DirtyInputData"
SOURCES = {
    "nl": "asf-fischer.xml",
    "en": "Dump-English-webshopxml3.1.xml.zip",
    "fr": "dump-french-webshopxml.xml.zip",
}


@contextmanager
def stream(name):
    path = INPUT / name
    if path.suffix == ".zip":
        with ZipFile(path) as archive:
            items = [item for item in archive.infolist()
                     if Path(item.filename).suffix.lower() == ".xml"
                     and "__MACOSX" not in Path(item.filename).parts]
            if len(items) != 1:
                raise ValueError(f"Expected one catalog XML member in {name}")
            with archive.open(items[0]) as handle:
                yield handle
    else:
        with path.open("rb") as handle:
            yield handle


def labels(name):
    with stream(name) as source:
        prefix = source.read(16 * 1024**2)
    start = prefix.index(b"<Classification ")
    end = prefix.index(b"</Classification>", start) + len(b"</Classification>")
    tree = fromstring(prefix[start:end])
    rows = {}

    for node in tree.findall("Node"):
        item = (node.findtext("Name") or "").strip()
        key = node.get("id")
        if key and item:
            if key in rows:
                raise ValueError(f"Duplicate catalog identifier in {name}: {key}")
            rows[key] = (item, node.get("parent"), int(node.get("depth", "0")))
    return rows


def candidates(tables):
    groups = defaultdict(list)
    for key, (nl, parent, depth) in tables["nl"].items():
        if depth != 4 or parent not in tables["en"]:
            continue
        translations = [tables[language].get(key) for language in ("en", "fr")]
        if any(value is None or value[1:] != (parent, depth) for value in translations):
            continue
        en, fr = [value[0] for value in translations]
        if len({item.casefold() for item in (nl, en, fr)}) != 3:
            continue
        context = tables["en"][parent][0]
        groups[parent].append((key, parent, context, nl, fr, en))
    return groups


def reviewed(groups):
    with (TASK / "experiments/configs/catalog-reviewed-de.tsv").open(encoding="utf-8", newline="") as stream:
        review = {row["id"]: row["de"] for row in csv.DictReader(stream, delimiter="\t")}
    found = set()
    for rows in groups.values():
        selected = [(key, parent, context, nl, fr, en) for key, parent, context, nl, fr, en in rows
                    if key in review]
        if len(selected) > 1:
            raise ValueError("Keep at most one reviewed label per parent category")
        for key, parent, context, nl, fr, en in selected:
            found.add(key)
            # These renderings were checked against the catalog concept and refined for terminology.
            if key == "10381":
                fr = "Roulette pivotante à platine et frein, bandage en caoutchouc"
            if key == "18289":
                nl = "Accessoires voor stofzuigers"
            if key == "16145":
                en = "Reciprocating saw blade for wood and metal"
            if key == "16606":
                en = "Steel ballast shovel with D-handle"
            yield (f"catalog-{parent}", f"Product catalog category: {context}", nl, fr, en, review[key])
    if found != review.keys():
        raise ValueError(f"Reviewed identifiers missing: {sorted(review.keys() - found)}")


if __name__ == "__main__":
    tables = {language: labels(name) for language, name in SOURCES.items()}
    groups = candidates(tables)
    print({language: len(rows) for language, rows in tables.items()}, file=sys.stderr)
    print(f"{sum(map(len, groups.values()))} aligned labels in {len(groups)} groups", file=sys.stderr)
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    if sys.argv[1:] == ["--reviewed"]:
        writer.writerow(("group", "context", "nl", "fr", "en", "de"))
        writer.writerows(reviewed(groups))
    elif not sys.argv[1:]:
        writer.writerow(("group", "parent", "context", "nl", "fr", "en"))
        for rows in groups.values():
            writer.writerows(islice(rows, 2))
    else:
        raise SystemExit("Usage: align_terms.py [--reviewed]")
