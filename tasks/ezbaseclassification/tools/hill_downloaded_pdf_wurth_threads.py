"""Inventory printed article identities from named Würth metric bolt columns."""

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
from teacher import FOLDER, update_current


ARTICLES = re.compile(r"(?<!\S)([0-9]{3}\.[0-9]{1,3}\.{1,2}[0-9]{1,4}(?:[A-Z]{1,3})?)(?!\S)")
HEADER = re.compile(r"Dia-Thread Pitch \(d\) +(?P<length>Length)\s*\(l\)\s*mm +(?P<article>Art\. No\.) +P\. Qty\.")
LENGTH = re.compile(r"(?<!\S)([0-9]{1,4}) +(?!\S)")


def metric_rows(page, issues):
    columns = ()
    ended = 0
    for number, line in enumerate(page.splitlines(), 1):
        if header := tuple((match.start("length"), match.start("article")) for match in HEADER.finditer(line)):
            columns = header
            ended = 0
            issues["supported table headers"] += len(header)
            continue
        if not columns:
            continue
        if not line.strip() or "Art. No." in line and "Length" in line:
            columns = ()
            continue
        matches = []
        for match in ARTICLES.finditer(line):
            length_columns = [length for length, article in columns if abs(match.start() - article) <= 3]
            if not length_columns:
                issues["formatted code outside article column"] += 1
                continue
            length_column, = length_columns
            prefix = line[max(0, length_column - 3):match.start()]
            lengths = [value for value in LENGTH.finditer(prefix) if value.start() <= 6]
            if len(lengths) != 1 or prefix[lengths[0].end():].strip():
                issues["matching code without adjacent length"] += 1
                continue
            length = int(lengths[0][1])
            if length != int(re.search(r"[0-9]+(?=[A-Z]*$)", match[1])[0]):
                issues["printed and encoded lengths differ"] += 1
                continue
            matches.append({"product_id": match[1], "line": number, "column": match.start() + 1,
                            "length_mm": length, "kind": "printed Würth article number"})
        ended = 0 if matches else ended + 1
        if ended == 3:
            columns = ()
        yield from matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    started = monotonic()
    config = read_json(args.config)
    assert_inputs(config)
    pages = extract_pages(ROOT / config["pdf"])
    if not pages[-1].strip():
        pages.pop()
    issues = Counter()
    rows = [{"page": index, **row} for index, page in enumerate(pages, 1) for row in metric_rows(page, issues)]
    identities = defaultdict(list)
    for row in rows:
        identities[row["product_id"]].append(row)
    reviewed = []
    for probe in config["probes"]:
        matches = [row for row in identities[probe["product_id"]] if row["page"] == probe["page"]]
        page = fold(pages[probe["page"] - 1])
        if len(matches) != 1 or any(fold(cue) not in page for cue in probe["source_cues"]):
            raise ValueError(f"Printed identity {probe['product_id']} did not verify on page {probe['page']}")
        reviewed.extend(matches)
    if set(config["excluded_probes"]) & identities.keys():
        raise ValueError("An inline or unverified article number entered the metric table inventory")
    previous = {tuple(sorted(row.items())) for row in normalized_rows(config["previous_rows"])}
    if not previous <= {tuple(sorted(row.items())) for row in rows}:
        raise ValueError("Named length columns lost previously verified article locations")
    added = [row for row in rows if tuple(sorted(row.items())) not in previous]
    duplicates = {identity: records for identity, records in identities.items() if len(records) > 1}
    path = FOLDER / f"{config['id']}.json"
    descriptor = persist(FOLDER / f"{config['id']}-identified-rows.jsonl.gz", rows)
    results = {"source_sha256": config["inputs"][config["pdf"]], "pages": len(pages),
               "pages_with_rows": len({row["page"] for row in rows}), "row_count": len(rows),
               "unique_printed_ids": len(identities), "repeated_id_locations": duplicates,
               "new_rows": len(added), "new_rows_by_page": Counter(row["page"] for row in added),
               "issues": issues, "verified_probes": reviewed, "row_evidence": descriptor, "training_eligible": False,
               "scope": "Metric thread and length article columns. No taxonomy labels are assigned.",
               "seconds": monotonic() - started}
    write_json(path, results)
    update_current(phase=f"Traced {len(identities)} printed metric bolt article numbers",
                   hill_metrics={"identified rows": len(rows), "unique printed IDs": len(identities)},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
