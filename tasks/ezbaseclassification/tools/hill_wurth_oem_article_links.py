"""Separate printed Würth article numbers from adjacent OEM references."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from hill_reviewed_pdf_products import extract_pages, fold
from teacher import FOLDER, update_current


HEADER = re.compile(r"(?P<oem>\bOEM No\.) {2,}(?P<article>Art\. No\.) {2,}(?P<type>Type)\b")
ARTICLE = re.compile(r"(?<!\S)[0-9]{3,4}\.[0-9]{2,8}(?:[.-][A-Z0-9]+)*(?!\S)")


def oem_rows(text, issues):
    columns = ()
    for number, line in enumerate(text.splitlines(), 1):
        if headings := tuple(HEADER.finditer(line)):
            columns = headings
            issues["supported OEM column headings"] += len(headings)
            continue
        if not line.strip():
            columns = ()
            continue
        for index, heading in enumerate(columns):
            end = columns[index + 1].start("oem") if index + 1 < len(columns) else len(line)
            near = [match for match in ARTICLE.finditer(line, max(0, heading.start("oem") - 3), end)
                    if abs(match.start() - heading.start("article")) <= 4]
            if len(near) != 1:
                if len(near) > 1:
                    issues["ambiguous article cell"] += 1
                continue
            match, = near
            raw_type = line[max(match.end(), heading.start("type") - 3):end].strip()
            if not raw_type or not any(char.isalpha() for char in raw_type):
                issues["article cell without a type column"] += 1
                continue
            oem_text = line[max(0, heading.start("oem") - 3):match.start()]
            yield {"product_id": match[0], "oem_reference": " ".join(oem_text.split()) or None,
                   "product_type": " ".join(raw_type.split()), "line": number, "column": match.start() + 1}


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
    rows = [{"page": page, **row} for page, text in enumerate(pages, 1) for row in oem_rows(text, issues)]
    by_id, by_reference = defaultdict(list), defaultdict(set)
    for row in rows:
        by_id[row["product_id"]].append(row)
        if row["oem_reference"]:
            by_reference[row["oem_reference"]].add(row["product_id"])
    checked = []
    for expected in config["probes"]:
        records = [row for row in by_id[expected["product_id"]] if row["page"] == expected["page"]
                   and row["oem_reference"] == expected["oem_reference"]]
        if len(records) != 1 or fold(expected["type"]) != fold(records[0]["product_type"]):
            raise ValueError(f"Expected independently reviewed table row missing for {expected['product_id']}")
        checked.extend(records)
    output = FOLDER / f"{config['id']}.json"
    artifact = persist(FOLDER / f"{config['id']}-printed-oem-article-links.jsonl.gz", rows)
    types = {identity: sorted({record["product_type"] for record in items}) for identity, items in by_id.items()
             if len({fold(record["product_type"]) for record in items}) > 1}
    links = {reference: sorted(items) for reference, items in by_reference.items() if len(items) > 1}
    result = {"source_sha256": config["inputs"][config["pdf"]], "pages": len(pages),
              "pages_with_rows": len({row["page"] for row in rows}), "row_count": len(rows),
              "distinct_wurth_article_ids": len(by_id), "distinct_printed_oem_values": len(by_reference),
              "rows_with_no_oem_reference": sum(row["oem_reference"] is None for row in rows),
              "ids_with_multiple_type_strings": types, "oem_values_with_multiple_article_ids": links,
              "verified_probes": checked, "row_evidence": artifact, "issues": issues,
              "training_eligible": False, "seconds": monotonic() - started}
    write_json(output, result)
    update_current(phase=f"Separated {len(by_id):,} Würth IDs from their printed OEM references",
                   hill_metrics={"printed article IDs": len(by_id), "rows": len(rows)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
