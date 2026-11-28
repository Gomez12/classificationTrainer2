"""Read paired article and description cells from additional named Würth PDF columns."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from hill_reviewed_pdf_products import extract_pages, fold
from hill_wurth_article_layout_audit import ARTICLES, CELL
from hill_wurth_oem_article_links import ARTICLE
from teacher import FOLDER, update_current


QUANTITIES = {"p. qty.", "p. qty", "qty.", "qty"}
PRINTED_IDENTIFIER = re.compile(rf"{ARTICLE.pattern}|(?<!\S)\d{{8,12}}(?!\S)")
RANGE_TAIL = re.compile(rf"\s+(?:to|through|–|—)\s+({PRINTED_IDENTIFIER.pattern})", re.IGNORECASE)


def headings(line):
    cells = [cell for cell in CELL.finditer(line) if cell[0].strip()]
    names = [fold(cell[0]) for cell in cells]
    if "safecross p. no." in names or "oem no." in names:
        return ()
    registered = []
    for index, name in enumerate(names):
        if name not in ARTICLES:
            continue
        side = index - 1 if index and names[index - 1] == "description" else index + 1
        if side >= len(names) or names[side] != "description":
            continue
        if side < index:
            limit = None
        else:
            next_column = cells[side + 1] if side + 1 < len(cells) else None
            limit = (next_column.start() if next_column and names[side + 1] in QUANTITIES else
                     next_column.start() - 4 if next_column else None)
        registered.append((cells[index].start(), cells[side].start(), limit, side < index))
    return registered


def article_rows(page, issues):
    active = ()
    header_line = 0
    for number, line in enumerate(page.splitlines(), 1):
        if current := headings(line):
            active, header_line = current, number
            issues["description and identity tables"] += len(active)
            continue
        if not line.strip() or any(fold(cell[0]) in ARTICLES for cell in CELL.finditer(line)):
            active = ()
            continue
        for article_column, description_column, end, description_first in active:
            cells = [match for match in PRINTED_IDENTIFIER.finditer(line) if abs(match.start() - article_column) <= 4]
            if len(cells) != 1:
                issues["competing article cells"] += len(cells) > 1
                continue
            cell, = cells
            if description_first:
                text = " ".join(line[max(0, description_column - 3):cell.start()].split())
            else:
                text = " ".join(line[max(description_column - 3, cell.end()):end].split())
            if not text or not any(char.isalpha() for char in text):
                issues["article cell without adjacent literal description"] += 1
                continue
            record = {"product_id": cell[0], "description": text, "line": number, "column": cell.start() + 1,
                      "description_column": description_column + 1, "header_line": header_line}
            if interval := RANGE_TAIL.match(line, cell.end()):
                record["range_end"] = interval[1]
            yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    pages = extract_pages(ROOT / config["pdf"])
    counts = Counter()
    rows, ranges = [], []
    for number, page in enumerate(pages, 1):
        for row in article_rows(page, counts):
            target = ranges if "range_end" in row else rows
            target.append({"page": number, **row})
    indexed = defaultdict(list)
    for row in rows:
        indexed[row["product_id"]].append(row)
    probes = []
    for item in config["probes"]:
        found = [row for row in indexed[item["product_id"]] if row["page"] == item["page"]
                 and fold(row["description"]) == fold(item["description"])]
        if len(found) != 1:
            raise ValueError(f"A separately checked Würth article cell did not verify: {item['product_id']}")
        probes.extend(found)
    for item in config["range_probes"]:
        if sum(all(row[key] == value for key, value in item.items()) for row in ranges) != 1:
            raise ValueError(f"A separately checked article range was not preserved: {item['product_id']}")
    previous = {row[descriptor["identity_field"]] for descriptor in config["prior_identities"]
                for row in normalized_rows(descriptor["rows"])}
    conflicts = {key: sorted({row["description"] for row in values}) for key, values in indexed.items()
                 if len({fold(row["description"]) for row in values}) > 1}
    panel = persist(FOLDER / f"{config['id']}.jsonl.gz", rows)
    report = FOLDER / f"{config['id']}.json"
    write_json(report, {"rows": panel, "article_ids": len(indexed), "pages": len({row["page"] for row in rows}),
                        "new_ids_against_existing_tables": len(indexed.keys() - previous),
                        "inconsistent_printed_descriptions": len(conflicts),
                        "conflicts": dict(list(sorted(conflicts.items()))[:16]), "issues": counts,
                        "printed_article_ranges": ranges,
                        "verified_probes": probes, "training_eligible": False, "seconds": monotonic() - started})
    update_current(phase=f"Read adjacent descriptions for {len(indexed):,} printed Würth article IDs",
                   hill_metrics=dict(counts), provenance={"path": report.relative_to(ROOT).as_posix(),
                                                        "sha256": digest(report)}, device="cpu")


if __name__ == "__main__":
    main()
