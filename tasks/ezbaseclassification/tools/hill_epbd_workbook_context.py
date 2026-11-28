"""Trace EPBD article names to descriptive entries in their workbook's own glossary."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from itertools import islice
from pathlib import Path
import re
import sys
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from teacher import FOLDER, RELEASE, update_current


GLOSSARY = {"Classification (FR)": ("fr", "description"), "Classificatie (NL)": ("nl", "omschrijving")}
ARTICLE_HEADERS = ("merk", "productnaam", "productid", "productclassificatie")
OOXML_BREAK = re.compile(r"(?<!_x005F)_x000[ADad]_")


def clean(value):
    return " ".join(OOXML_BREAK.sub(" ", str(value or "")).split())


def glossary_entries(rows, label_heading):
    rows = iter(rows)
    for cells in islice(rows, 15):
        headings = [clean(value).casefold() for value in cells]
        if "code" in headings and label_heading in headings:
            code_position, label_position = headings.index("code"), headings.index(label_heading)
            break
    else:
        raise ValueError("The EPBD glossary headings were not found")
    for cells in rows:
        if len(cells) <= max(code_position, label_position):
            continue
        code, label = clean(cells[code_position]), clean(cells[label_position])
        if label and re.fullmatch(r"[1-9][0-9]*(?:\.[a-z0-9]+)+", code, flags=re.IGNORECASE):
            yield code, label


def source_articles(source):
    sys.path.insert(0, str(RELEASE))
    from runtime.archives import spreadsheet
    from tasks.ezbaseclassification.deliverables.agenttrained.runtime.downloaded_supplier import header_key

    terms, rows, issues = defaultdict(dict), [], Counter()
    with closing(spreadsheet(source.read_bytes())) as sheets:
        for sheet, values in sheets:
            if sheet in GLOSSARY:
                language, heading = GLOSSARY[sheet]
                for code, label in glossary_entries(values, heading):
                    previous = terms[code].setdefault(language, label)
                    if previous != label:
                        raise ValueError(f"Conflicting {language} glossary descriptions for {code}")
                continue
            values = iter(values)
            for ordinal, cells in enumerate(islice(values, 15), 1):
                headings = list(map(header_key, cells))
                if all(name in headings for name in ARTICLE_HEADERS):
                    indices = [headings.index(name) for name in ARTICLE_HEADERS]
                    break
            else:
                continue
            for location, cells in enumerate(values, ordinal + 1):
                brand, name, identity, code = (str(cells[index] or "") if index < len(cells) else ""
                                               for index in indices)
                if not any((brand, name, identity, code)):
                    issues["Rows without product fields"] += bool(any(cells))
                    continue
                if not (identity.strip() and name.strip()):
                    issues["Product rows missing required identifier or product name"] += 1
                    continue
                rows.append({"sheet": sheet, "row": location, "product_id": identity.strip(), "brand": clean(brand),
                             "product_name": clean(name), "external_code": clean(code),
                             "cleaned_line_breaks": bool(OOXML_BREAK.search(name))})
    if not terms:
        raise ValueError("No usable EPBD glossary descriptions were read")
    return terms, rows, issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    terms, rows, issues = source_articles(ROOT / config["workbook"])
    layouts, unresolved, categories = Counter(), Counter(), Counter()
    samples, variants = defaultdict(list), defaultdict(set)
    for row in rows:
        code = row["external_code"]
        labels = terms.get(code, {})
        bucket = "two glossary languages" if len(labels) == 2 else "one glossary language" if labels else "unresolved"
        layouts[bucket] += 1
        categories[code] += 1
        variants[row["product_id"]].add((row["product_name"], code))
        if not labels:
            unresolved[code] += 1
        priority = sha256(f"{code}|{row['product_id']}".encode()).hexdigest()
        samples[code].append((priority, row, labels))
    selected = []
    for code, options in sorted(samples.items()):
        seen = set()
        for _, row, labels in sorted(options, key=lambda option: option[0]):
            if row["brand"] in seen or len(variants[row["product_id"]]) != 1:
                continue
            selected.append({**row, "external_context": labels, "expected": None, "label_status": "unreviewed"})
            seen.add(row["brand"])
            if len(seen) == config["groups_per_code"]:
                break
    descriptor = persist(FOLDER / f"{config['id']}-unlabeled-evidence.jsonl.gz", selected)
    result = {"workbook": config["workbook"], "source_sha256": config["inputs"][config["workbook"]],
              "identified": len(rows), "unique_workbook_ids": len(variants), "external_glossary_codes": len(terms),
              "worksheet_coverage": Counter(row["sheet"] for row in rows), "glossary_coverage": layouts,
              "names_with_normalized_line_break": sum(row["cleaned_line_breaks"] for row in rows),
              "multiple_name_or_code_for_one_id": sum(len(values) > 1 for values in variants.values()),
              "issues": issues, "unresolved_external_descriptions": unresolved.most_common(15),
              "distinct_observed_external_codes": len(categories), "unlabeled_sample": descriptor,
              "training_eligible": False, "seconds": monotonic() - started}
    path = FOLDER / f"{config['id']}.json"
    write_json(path, result)
    update_current(phase=f"Profiled external glossary context for {len(rows):,} EPBD records",
                   hill_metrics={"workbook IDs": len(variants), "source categories": len(categories),
                                 "samples for independent review": descriptor["records"]},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
