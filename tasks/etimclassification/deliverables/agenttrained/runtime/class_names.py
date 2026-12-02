"""Read optional German class captions while retaining authoritative ETIM codes."""

import csv

from .decisions import label


def read_class_names(path):
    with open(path, newline="", encoding="utf-8") as stream:
        entries = {}
        for row in csv.DictReader(stream, delimiter="\t"):
            code = row["class_id"]
            caption = row["caption"].strip()
            if code in entries or not caption:
                raise ValueError(f"Invalid or repeated German class caption: {code}")
            entries[code] = row
    return entries


def localized_catalogs(catalogs, entries):
    display = {}
    for version, catalog in catalogs.items():
        translated = dict(catalog["Class"])
        for code, row in entries.items():
            if code not in translated:
                continue
            entry = translated[code]
            if any(key.lower().split("-")[0] == "de" for key in entry["labels"]):
                continue
            caption = f'{row["caption"]} ({label(entry, "en")})'
            translated[code] = {**entry, "labels": {**entry["labels"], "de": caption}}
        display[version] = {**catalog, "Class": translated}
    return display
