"""Verify article boundaries in a multi-column PDF against its matching workbook."""

import argparse
from collections import Counter
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import monotonic
from unicodedata import normalize

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from teacher import FOLDER, RELEASE, update_current


PRICE_ROW = re.compile(r"^\s*(\S(?:.*?\S)?)\s{2,}([0-9]{6})\s{2,}([\d.]+,\d{2})\s*$")


def boundaries(page):
    for line in page.splitlines():
        columns = [match.start() for match in re.finditer("Artikelbezeichnung", line)]
        if len(columns) == line.count("Art.-Nr.") == line.count("Preis (€)") == 3:
            yield line, columns


def extracted_articles(text):
    for page_number, page in enumerate(text.split("\f"), 1):
        spans = list(boundaries(page))
        if not spans:
            continue
        if len(spans) != 1:
            raise ValueError(f"Multiple article table headers on page {page_number}")
        header, columns = spans[0]
        lines = page.partition(header)[2].splitlines()
        edges = [0, *columns[1:]]
        for line_number, text_line in enumerate(lines, 1):
            for column, begin in enumerate(edges):
                end = edges[column + 1] if column + 1 < len(edges) else len(text_line)
                if match := PRICE_ROW.fullmatch(text_line[begin:end]):
                    title, article_id, _ = match.groups()
                    yield {"product_id": article_id, "title": title, "language": "de", "page": page_number,
                           "locator": f"page:{page_number}:table-line:{line_number}:column:{column + 1}"}


def normalized_text(value):
    return " ".join(normalize("NFKC", value).casefold().split())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, required=True)
    started = monotonic()
    cfg = read_json(cli.parse_args().config)
    assert_inputs(cfg)
    sys.path.insert(0, str(RELEASE))
    from tasks.ezbaseclassification.deliverables.agenttrained.runtime.downloaded_supplier import xlsx_records

    tool = shutil.which("pdftotext")
    if tool is None:
        raise RuntimeError("Poppler text extraction is unavailable in this environment")
    pdf = ROOT / cfg["pdf"]
    workbook = ROOT / cfg["workbook"]
    parsed = subprocess.run((tool, "-layout", str(pdf), "-"), capture_output=True, check=True, timeout=45)
    text = parsed.stdout.decode("utf-8")
    if len(text) > 8 * 1024 * 1024:
        raise ValueError("The price tables exceed the supported text size")
    extracted = list(extracted_articles(text))
    reference = {}
    for product in xlsx_records(workbook, {}):
        if product.product_id and product.evidence.startswith("Name: ") and not product.reason:
            reference[product.product_id] = product.evidence.removeprefix("Name: ")
    if not reference or not extracted:
        raise ValueError("The PDF and matching workbook must both identify articles")
    counts, reviewed, found = Counter(), [], set()
    for row in extracted:
        article = row["product_id"]
        if article in found:
            counts["duplicate PDF identifier"] += 1
            continue
        found.add(article)
        if article not in reference:
            counts["PDF identifier not in workbook"] += 1
            continue
        counts["same article ID"] += 1
        if normalized_text(reference[article]) != normalized_text(row["title"]):
            counts["different title"] += 1
            continue
        counts["same title and ID"] += 1
        reviewed.append({**row, "source": pdf.name, "classification_label": None,
                         "verification": "matching supplier price workbook ID and title"})
    counts["workbook identifier not read from PDF"] = len(reference.keys() - found)
    traced = persist(FOLDER / f"{cfg['id']}-matched-articles.jsonl.gz", reviewed)
    path = FOLDER / f"{cfg['id']}.json"
    version = subprocess.run((tool, "-v"), capture_output=True, text=True, check=False, timeout=5).stderr.splitlines()[0]
    result = {"catalog_pages_with_tables": sum(bool(list(boundaries(page))) for page in text.split("\f")),
              "pdf_articles": len(extracted), "workbook_article_ids": len(reference), "paired": counts,
              "format_tool": version, "verified_inputs": {key: cfg["inputs"][cfg[key]] for key in ("pdf", "workbook")},
              "articles": traced, "seconds": monotonic() - started}
    write_json(path, result)
    update_current(phase=f"Verified {len(reviewed)} PDF article IDs and titles against the equivalent workbook",
                   hill_metrics=dict(counts), provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
