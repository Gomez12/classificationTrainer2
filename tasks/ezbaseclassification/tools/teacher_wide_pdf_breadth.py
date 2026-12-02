"""Check PDF article boundaries against a same-supplier workbook."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

from pypdf import PdfReader
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_downloaded_pdf_prices import extracted_articles, normalized_text
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.downloaded_supplier import xlsx_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    start = perf_counter()
    reader = PdfReader(ROOT / config["pdf"])
    workbook = {}
    for article in xlsx_records(ROOT / config["workbook"], {}):
        if article.product_id and not article.reason and article.evidence.startswith("Name: "):
            title = article.evidence.removeprefix("Name: ")
            if workbook.setdefault(article.product_id, title) != title:
                workbook[article.product_id] = None
    counts = Counter()
    tracked, seen, pages = [], set(), set()
    for page_number, page in enumerate(reader.pages, 1):
        text = page.extract_text(extraction_mode="layout")
        counts["pages_read"] += 1
        for row in extracted_articles(text):
            candidate = row["product_id"]
            source = workbook.get(candidate)
            pages.add(page_number)
            counts["printed_table_rows"] += 1
            if candidate in seen:
                counts["duplicate_pdf_identifier"] += 1
                continue
            seen.add(candidate)
            if not source:
                counts["missing_or_conflicting_workbook_identifier"] += 1
            elif normalized_text(source) != normalized_text(row["title"]):
                counts["different_title"] += 1
            else:
                counts["same_article_id_and_title"] += 1
                tracked.append({**row, "page": page_number,
                                "locator": row["locator"].replace("page:1:", f"page:{page_number}:", 1),
                                "classification": None, "validation": "same exact PDF and workbook ID and title"})
    path = ROOT / config["output"]
    trace = path.with_name(path.stem + "-unlabeled-articles.json")
    write_json(trace, tracked)
    write_json(path, {"pages_total": len(reader.pages), "pages_with_rows": len(pages),
                      "workbook_ids": len(workbook), "counts": counts,
                      "source_articles": {"path": trace.relative_to(ROOT).as_posix(), "sha256": digest(trace)},
                      "verified_labels": 0, "training_eligible": False, "seconds": perf_counter() - start})


if __name__ == "__main__":
    main()
