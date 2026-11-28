"""Recover KNIPEX article IDs from verified part-number and GTIN columns."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_downloaded_pdf_article_tables import valid_gtin_13
from hill_model import assert_inputs
from hill_reviewed_pdf_products import extract_pages
from teacher import FOLDER, update_current


PREFIX = "4003773"
HEADER = re.compile(r"(?P<part>\bPart No\.)[ \t]+(?P<suffix>4003773-)")
SUFFIX = re.compile(r"(?<!\S)[0-9]{6}(?!\S)")
PART = re.compile(r"[0-9]{2} [A-Z0-9]{2,4}(?: [A-Z0-9][A-Z0-9./-]{0,7}){0,4}")


def part_rows(page, issues):
    columns = None
    for line_number, line in enumerate(page.splitlines(), 1):
        if heading := HEADER.search(line):
            columns = heading.start("part"), heading.start("suffix")
            issues["supported part headings"] += 1
            continue
        if columns is None:
            continue
        if not line.strip():
            columns = None
            continue
        part_column, suffix_column = columns
        for suffix in SUFFIX.finditer(line):
            if abs(suffix.start() - suffix_column) > 4:
                continue
            part = " ".join(line[max(0, part_column - 2):suffix.start()].split())
            if not PART.fullmatch(part):
                issues["part cell outside supported form"] += 1
                continue
            gtin = PREFIX + suffix[0]
            if not valid_gtin_13(gtin):
                issues["invalid GTIN check digit"] += 1
                continue
            yield {"product_id": part, "gtin": gtin, "line": line_number, "column": part_column + 1,
                   "suffix_column": suffix.start() + 1, "kind": "printed part number and GTIN"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    pages = extract_pages(ROOT / config["pdf"])
    if not pages[-1].strip():
        pages.pop()
    issues = Counter()
    rows = [{"page": page, **row} for page, text in enumerate(pages, 1) for row in part_rows(text, issues)]
    by_id, by_gtin = defaultdict(set), defaultdict(set)
    cells = {(row["page"], row["product_id"], row["gtin"]) for row in rows}
    for row in rows:
        by_id[row["product_id"]].add(row["gtin"])
        by_gtin[row["gtin"]].add(row["product_id"])
    verified, missing = [], []
    for probe in config["probes"]:
        key = probe["page"], probe["product_id"], PREFIX + probe["row_code"]
        (verified if key in cells else missing).append(probe)
    if not verified or not rows:
        raise ValueError("The declared part-number and GTIN layout could not be verified")
    output = FOLDER / f"{config['id']}.json"
    descriptor = persist(FOLDER / f"{config['id']}-part-number-gtin-rows.jsonl.gz", rows)
    ambiguous_parts = {part: sorted(numbers) for part, numbers in by_id.items() if len(numbers) > 1}
    ambiguous_gtins = {gtin: sorted(numbers) for gtin, numbers in by_gtin.items() if len(numbers) > 1}
    result = {"source_sha256": config["inputs"][config["pdf"]], "pages": len(pages),
              "pages_with_rows": len({row["page"] for row in rows}), "row_count": len(rows),
              "unique_parts": len(by_id), "unique_gtins": len(by_gtin), "rows": descriptor,
              "ambiguous_parts": ambiguous_parts, "ambiguous_gtins": ambiguous_gtins,
              "verified_prior_probes": verified, "unresolved_prior_probes": missing, "issues": issues,
              "training_eligible": False, "seconds": monotonic() - started}
    write_json(output, result)
    update_current(phase=f"Read {len(by_id):,} printed KNIPEX part numbers from verified table columns",
                   hill_metrics={"printed part numbers": len(by_id), "valid unique GTINs": len(by_gtin)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
