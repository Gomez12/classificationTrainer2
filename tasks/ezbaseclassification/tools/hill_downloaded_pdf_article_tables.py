"""Measure identifiable article rows in two downloaded PDF table layouts."""

import argparse
from collections import Counter
from pathlib import Path
import re
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from hill_reviewed_pdf_products import extract_pages, fold
from teacher import FOLDER, update_current


GTIN = re.compile(r"(?<![0-9])([0-9]) {1,5}([0-9]{6}) {1,5}([0-9]{6})(?![0-9])")
ARTICLE_CODE = re.compile(r"\bArtikel-Code:\s*([0-9]{5}\.[0-9]{3})\b")
NUMERIC_CELL = re.compile(r"(?<![A-Za-z])\d+(?:[.,]\d+)?(?![A-Za-z])")
DESIGNATION = re.compile(r"[A-Z0-9][A-Z0-9 /+.,-]{2,39}")


def valid_gtin_13(value):
    return sum(int(digit) * (1 if position % 2 == 0 else 3)
               for position, digit in enumerate(value)) % 10 == 0


def reyher_rows(lines, issues):
    columns = ()
    codes = {match[1] for line in lines for match in ARTICLE_CODE.finditer(line)}
    for number, line in enumerate(lines, 1):
        if "Abmessungen" in line and "VE" in line and "GTIN" in line:
            columns = tuple(match.start() for match in re.finditer(r"\bGTIN\b", line))
        if not columns:
            continue
        for match in GTIN.finditer(line):
            identity = "".join(match.groups())
            if not any(abs(match.start() - column) <= 5 for column in columns):
                issues["GTIN outside an identified column"] += 1
                continue
            if not valid_gtin_13(identity):
                issues["GTIN with invalid check digit"] += 1
                continue
            yield {"product_id": identity, "line": number, "column": match.start() + 1,
                   "group_hint": next(iter(codes)) if len(codes) == 1 else None, "kind": "printed GTIN"}


def skf_rows(lines, issues):
    column = None
    for number, line in enumerate(lines, 1):
        if "load ratings" in line and "Mass" in line:
            header = re.search(r"\bDesignation\b", line)
            column = header.start() if header else None
            continue
        if column is None or len(line) <= column:
            continue
        start = max(0, column - 6)
        cell = re.search(r" {2,}(\S.*)$", line[start:])
        if cell is None:
            continue
        position = start + cell.start(1)
        if abs(position - column) > 3 or len(NUMERIC_CELL.findall(line[:position])) < 5:
            continue
        token = " ".join(cell[1].split())
        if not DESIGNATION.fullmatch(token) or sum(character.isdigit() for character in token) < 3:
            issues["Unrecognized designation cell"] += 1
            continue
        yield {"product_id": token, "line": number, "column": position + 1,
               "group_hint": None, "kind": "printed supplier designation"}


def inspect_document(source, reader, probes):
    pages = extract_pages(source)
    if pages and not pages[-1].strip():
        pages.pop()
    issues = Counter()
    rows = [{"page": page, **row} for page, text in enumerate(pages, 1)
            for row in reader(text.splitlines(), issues)]
    identities = Counter(row["product_id"] for row in rows)
    reviewed = []
    for probe in probes:
        matches = [row for row in rows if row["page"] == probe["page"] and row["product_id"] == probe["product_id"]]
        page = pages[probe["page"] - 1]
        if len(matches) != 1 or any(fold(fragment) not in fold(page) for fragment in probe["source_cues"]):
            raise ValueError(f"Required article evidence did not verify on page {probe['page']}: {probe['product_id']}")
        reviewed.append(matches[0])
    return rows, {"pages": len(pages), "pages_with_rows": len({row["page"] for row in rows}),
                  "row_count": len(rows), "unique_printed_ids": len(identities),
                  "ids_on_multiple_rows": sum(count > 1 for count in identities.values()),
                  "with_same_page_article_code_hint": sum(bool(row["group_hint"]) for row in rows),
                  "issues": issues, "verified_probes": reviewed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    readers = {"reyher": reyher_rows, "skf": skf_rows}
    results = {}
    for supplier, source in config["sources"].items():
        rows, report = inspect_document(ROOT / source["pdf"], readers[supplier], source["probes"])
        descriptor = persist(FOLDER / f"{config['id']}-{supplier}-identified-rows.jsonl.gz", rows)
        results[supplier] = {**report, "row_evidence": descriptor, "source_sha256": config["inputs"][source["pdf"]],
                             "training_eligible": False}
        update_current(phase=f"Profiled {report['row_count']:,} identified PDF rows for {supplier}",
                       hill_metrics={key: value["row_count"] for key, value in results.items()}, device="cpu")

    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"sources": results, "seconds": monotonic() - started,
                     "scope": "Table rows with traceable printed identities. The inventory assigns no catalog classes."})
    update_current(phase=f"Profiled printed article identities in {len(results)} downloaded PDF layouts",
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
