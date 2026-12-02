"""Separate highly rated industrial terms from the public IATE TBX export."""

import argparse
from collections import Counter, defaultdict, deque
import csv
from hashlib import sha256
from pathlib import Path
import re
from zipfile import ZipFile

from defusedxml.ElementTree import iterparse

from five_supplier_screen import normalize, records


LANGUAGES = ("nl", "fr", "en", "de")
LANGUAGE_ATTRIBUTE = "{http://www.w3.org/XML/1998/namespace}lang"
DOMAINS = {
    "48": "Transport",
    "64": "Production technology and research",
    "66": "Energy",
    "68": "Industry",
}
INDUSTRIAL_FIELDS = {
    "6411": "Technology and technical regulations",
    "6816": "Metal industries",
    "6821": "Mechanical engineering",
    "6826": "Electrical engineering and electronics",
    "6831": "Construction and public works",
    "6836": "Woodworking",
    "6841": "Leather and textile industries",
}


def term_rank(term):
    status = term.findtext("descrip[@type='reliabilityCode']", "").strip()
    kind = term.findtext("termNote[@type='termType']", "").strip()
    label = " ".join(term.findtext("term", "").split())
    if status not in ("3", "4") or kind != "fullForm":
        return None
    if not 3 <= len(label) <= 100 or not 1 <= len(label.split()) <= 10 or re.search(r"[\n<>]", label):
        return None
    return int(status), -len(label), label


def extract(archive, protected, focused):
    with ZipFile(archive) as zip_file:
        members = [member for member in zip_file.namelist() if member.lower().endswith(".tbx")]
        if len(members) != 1:
            raise ValueError("Expected a single official TBX export")
        with zip_file.open(members[0]) as source:
            for _, concept in iterparse(source, events=("end",), forbid_entities=True, forbid_external=True):
                if concept.tag != "termEntry":
                    continue
                item = concept_row(concept, protected, focused)
                if item is not None:
                    yield item
                concept.clear()


def concept_row(concept, protected, focused):
    fields = sorted({
        code.strip() for item in concept.findall("descripGrp/descrip[@type='subjectField']")
        for code in re.split(r"[;,\s]+", item.text or "") if code.strip()[:2] in DOMAINS
    })
    if focused:
        fields = [field for field in fields if field in INDUSTRIAL_FIELDS]
    if not fields:
        return
    by_lang = {}
    for set_ in concept.findall("langSet"):
        lang = set_.get(LANGUAGE_ATTRIBUTE)
        if lang not in LANGUAGES:
            continue
        terms = [rank for term in set_.findall("tig") if (rank := term_rank(term)) is not None]
        if terms:
            by_lang[lang] = max(terms)[2]
    if not all(lang in by_lang for lang in LANGUAGES):
        return
    forms = [normalize(by_lang[lang]) for lang in LANGUAGES]
    if len(set(forms)) < 3 or any(form in protected or not form for form in forms):
        return
    group = concept.get("id", "").lower()
    if not re.fullmatch(r"iate-\d+", group):
        return
    context = INDUSTRIAL_FIELDS[fields[0]] if focused else DOMAINS[fields[0][:2]]
    return {"group": group, "context": context, **by_lang}, fields[0], tuple(forms)


def select(rows, cap):
    families = defaultdict(list)
    seen = set()
    for row, domain, forms in rows:
        if forms not in seen:
            families[domain].append(row)
            seen.add(forms)
    queue = deque((domain, iter(sorted(rows, key=lambda row: sha256(row["group"].encode()).digest())))
                  for domain, rows in sorted(families.items()))
    for _ in range(cap):
        selected = None
        while queue and selected is None:
            domain, proposals = queue.popleft()
            selected = next(proposals, None)
            if selected:
                queue.append((domain, proposals))
        if selected is None:
            return
        yield selected, domain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--protect", type=Path, action="append", required=True)
    parser.add_argument("--cap", type=int, default=4000)
    parser.add_argument("--industrial-focus", action="store_true")
    args = parser.parse_args()
    protected = {
        normalize(row[lang]) for path in args.protect for row in records(path) for lang in LANGUAGES if row.get(lang)
    }
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("group", "context", *LANGUAGES), delimiter="\t",
                                lineterminator="\n")
        writer.writeheader()
        counts = Counter()
        for row, domain in select(extract(args.archive, protected, args.industrial_focus), args.cap):
            writer.writerow(row)
            counts[domain] += 1
    print(f"{sum(counts.values())} four-language entries across {len(counts)} subject fields")
    print(dict(counts))


if __name__ == "__main__":
    main()
