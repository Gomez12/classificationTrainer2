"""Recognize explicit catalog class roles in German product titles."""

import csv
import re
from collections import defaultdict

RELATED_ITEM = re.compile(r"\b(?:für|passend|geeignet|kompatibel|zubehör|ersatzteil|ersatz für)\b", re.I)
STOCK_CODE = re.compile(r"(?=.*\d)[A-Za-z0-9][A-Za-z0-9_.+/-]{2,}")


def load_class_roles(path, catalogs):
    known = {code for catalog in catalogs.values() for code in catalog["Class"]}
    with open(path, newline="", encoding="utf-8") as stream:
        rules = list(csv.DictReader(stream, delimiter="\t"))
    if any(row["class_id"] not in known or not row["rationale"].strip() for row in rules):
        raise ValueError("Unrecognized or unexplained catalog class anchor")
    return [(row["class_id"], re.compile(row["title"], re.I),
             re.compile(row["proof"], re.I) if row["proof"] else None)
            for row in rules]


def title_anchor(locale, evidence, menu, rules, *, secondary=False):
    if locale.split("-")[0].lower() != "de":
        return None
    first, separator, following = evidence.partition(" | ")
    if secondary and separator and STOCK_CODE.fullmatch(first.strip()):
        first = following.split(" | ", 1)[0]
    title = first[:145]
    eligible = set(menu)
    hits = set()
    for code, name, proof in rules:
        if code not in eligible or (proof and not proof.search(evidence)):
            continue
        for match in name.finditer(title):
            prefix = title[:match.start()]
            if len(prefix.split()) <= 4 and not RELATED_ITEM.search(prefix):
                hits.add(code)
                break
    return next(iter(hits)) if len(hits) == 1 else None


def load_native_roles(path, catalogs):
    known = {code for catalog in catalogs.values() for code in catalog["Class"]}
    rules = defaultdict(list)
    with open(path, encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["class_id"] not in known or not row["rationale"].strip():
                raise ValueError("Unknown catalog role in native product rules")
            rules[row["source"]].append((re.compile(row["title"], re.I), row["class_id"], row["rationale"]))
    return rules


def native_matches(evidence, rules):
    title = evidence.split(" | ", 1)[0]
    return [(code, rationale) for rule, code, rationale in rules if rule.search(title) or rule.search(evidence)]


def catalog_native_role(evidence, catalog, rules):
    hits = {code for code, _ in native_matches(evidence, rules) if code in catalog["Class"]}
    return next(iter(hits)) if len(hits) == 1 else None


def native_pdf_source(row):
    source = row.get("source", "")
    if source.partition("!page=")[0].casefold().endswith(".pdf") and "!page=" in source:
        return (row.get("supplier_id") or "").casefold()
    return ""
