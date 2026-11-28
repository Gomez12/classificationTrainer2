"""Inventory article-number column layouts in the supplied Würth PDF."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from hill_reviewed_pdf_products import extract_pages, fold
from teacher import FOLDER, update_current


CELL = re.compile(r"\S(?:[^ ]| (?! ))*")
ARTICLES = {"art. no.", "art. #", "article number", "item no.", "item #"}
POSSIBLE_ID = re.compile(r"(?<!\S)[0-9]{2,}(?:[.-]+[0-9A-Z]+)+(?!\S)")
INLINE = re.compile(r"\b(?:Art\. No\.|Art\. #|Article Number|Item No\.|Item #)[ \t]+[0-9]", re.IGNORECASE)


def extracted_headers(lines):
    for index, line in enumerate(lines):
        cells = [cell for cell in CELL.finditer(line) if cell[0].strip()]
        names = [fold(cell[0]) for cell in cells]
        if len(names) < 2:
            continue
        for position, name in enumerate(names):
            if name not in ARTICLES:
                continue
            nearby = names[max(0, position - 2):position + 2]
            yield index, cells[position].start(), " | ".join(nearby)


def row_probes(lines, index, column):
    possible = []
    for position, line in enumerate(lines[index + 1:], index + 2):
        if not line.strip():
            break
        aligned = [match[0] for match in POSSIBLE_ID.finditer(line) if abs(match.start() - column) <= 4]
        if aligned:
            possible.extend({"line": position, "observed": value} for value in aligned)
    return possible


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    pages = extract_pages(ROOT / config["pdf"])
    if not pages[-1].strip():
        pages.pop()
    layouts = defaultdict(Counter)
    samples = defaultdict(list)
    pages_with_headers = set()
    inline = 0
    for page, text in enumerate(pages, 1):
        lines = text.splitlines()
        inline += len(INLINE.findall(text))
        for index, column, signature in extracted_headers(lines):
            counts = layouts[signature]
            possible = row_probes(lines, index, column)
            counts["column occurrences"] += 1
            counts["aligned candidate cells"] += len(possible)
            pages_with_headers.add(page)
            if len(samples[signature]) < 3 and possible:
                samples[signature].append({"page": page, "line": index + 1, "column": column + 1,
                                           "nearby_cells": possible[:3]})
    output = FOLDER / f"{config['id']}.json"
    report = {"pages": len(pages), "pages_with_named_columns": len(pages_with_headers),
              "inline_article_like_references": inline, "distinct_header_signatures": len(layouts),
              "layouts": layouts, "sample_coordinates": samples, "training_eligible": False,
              "scope": "Header and aligned cell inventory with provisional printed values.",
              "seconds": monotonic() - started}
    write_json(output, report)
    update_current(phase=f"Profiled {len(layouts)} exact article column heading layouts",
                   hill_metrics={"pages with named columns": len(pages_with_headers),
                                 "distinct layouts": len(layouts)},
                   provenance={"path": output.relative_to(ROOT).as_posix(),"sha256":digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
