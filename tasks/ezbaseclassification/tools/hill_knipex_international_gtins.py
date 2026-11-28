"""Recover checked KNIPEX part rows with a separate international code."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_downloaded_pdf_article_tables import valid_gtin_13
from hill_knipex_printed_gtin_profile import PART, PREFIX, SUFFIX
from hill_model import assert_inputs
from hill_reviewed_pdf_products import extract_pages
from teacher import FOLDER, update_current


HEADER = re.compile(r"(?P<part>\bPart No\.) {2,}(?P<code>Code) {2,}(?P<gtin>4003773-)")
INTERNATIONAL_CODE = re.compile(r"[A-Za-z0-9-]+(?:[./][A-Za-z0-9-]+)+")


def international_rows(page, issues):
    heading = None
    lines = page.splitlines()
    for index, line in enumerate(lines):
        if candidate := HEADER.search(line):
            heading = candidate if index and "International" in lines[index - 1] else None
            issues["supported international code headings"] += bool(heading)
            continue
        if not line.strip():
            heading = None
        if heading is None:
            continue
        article_col, code_col, gtin_col = (heading.start(field) for field in ("part", "code", "gtin"))
        for suffix in SUFFIX.finditer(line):
            if abs(suffix.start() - gtin_col) > 4:
                continue
            part = " ".join(line[max(0, article_col - 2):code_col].split())
            code = line[code_col:suffix.start()].strip()
            gtin = PREFIX + suffix[0]
            if not PART.fullmatch(part) or not INTERNATIONAL_CODE.fullmatch(code):
                issues["incomplete or unsupported part/code cells"] += 1
                continue
            if not valid_gtin_13(gtin):
                issues["invalid GTIN check digit"] += 1
                continue
            yield {"product_id": part, "international_code": code, "gtin": gtin,
                   "line": index + 1, "column": article_col + 1, "suffix_column": suffix.start() + 1,
                   "kind": "printed part, international code and GTIN"}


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
    rows = [{"page": page, **row} for page, text in enumerate(pages, 1) for row in international_rows(text, issues)]
    known = defaultdict(set)
    for row in normalized_rows(config["previous_rows"]):
        known[row["product_id"]].add(row["gtin"])
    by_id = defaultdict(set)
    for row in rows:
        by_id[row["product_id"]].add(row["gtin"])
    for probe in config["probes"]:
        if sum(all(row[field] == value for field, value in probe.items()) for row in rows) != 1:
            raise ValueError(f"Missing verified KNIPEX international-code row for {probe['product_id']}")
    combined = {identity: known.get(identity, set()) | by_id.get(identity, set())
                for identity in known.keys() | by_id.keys()}
    output = FOLDER / f"{config['id']}.json"
    archive = persist(FOLDER / f"{config['id']}-international-part-gtin-rows.jsonl.gz", rows)
    if config.get("prior_layout_rows") and archive["payload_sha256"] != config["prior_layout_rows"]["payload_sha256"]:
        raise ValueError("Accounting changed the actual printed row evidence")
    report = {"pages_with_rows": len({row["page"] for row in rows}), "row_count": len(rows), "parts": len(by_id),
              "new_distinct_parts": len(by_id.keys() - known.keys()), "combined_distinct_parts": len(combined),
              "combined_part_conflicts": {identity: sorted(gtins) for identity, gtins in combined.items() if len(gtins) > 1},
              "rows": archive, "verified_probes": config["probes"], "issues": issues,
              "training_eligible": False, "seconds": monotonic() - started}
    write_json(output, report)
    update_current(phase="Verified international code and GTIN in a second KNIPEX table layout",
                   hill_metrics={"new printed parts": report["new_distinct_parts"], "all printed parts": len(combined)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
