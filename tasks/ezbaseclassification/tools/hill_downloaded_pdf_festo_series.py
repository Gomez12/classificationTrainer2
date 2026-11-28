"""Inventory Festo catalogue links as series references with page provenance."""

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


ONLINE_ROW = re.compile(r"^\s*online:\s*è\s+", re.IGNORECASE)
SERIES = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*")
ARTICLE_COLUMN = re.compile(r"^\s*(?:(?:Article|Part|Order)\s+(?:No\.|Number))(?=\s{2,}|\s*$)",
                            re.IGNORECASE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    pdf = ROOT / config["pdf"]
    pages = extract_pages(pdf)
    if not pages[-1].strip():
        pages.pop()
    references, issues, article_heads = [], Counter(), []
    for page, text in enumerate(pages, 1):
        for number, line in enumerate(text.splitlines(), 1):
            if ARTICLE_COLUMN.match(line):
                article_heads.append({"page": page, "line": number, "heading": line.strip()})
            if match := ONLINE_ROW.match(line):
                for token in re.finditer(r"\S+", line[match.end():]):
                    if not SERIES.fullmatch(token[0]):
                        issues["unrecognized online reference cell"] += 1
                        continue
                    references.append({"reference": token[0], "page": page, "line": number,
                                       "column": match.end() + token.start() + 1, "kind": "catalogue series link"})
    for probe in config["probes"]:
        shared = [row for row in references if row["reference"] == probe["reference"] and row["page"] == probe["page"]]
        if len(shared) != probe["appearances"] or any(fold(cue) not in fold(pages[probe["page"] - 1])
                                                      for cue in probe["cues"]):
            raise ValueError(f"The observed reference {probe['reference']} did not verify")
    unique = Counter(row["reference"] for row in references)
    output = FOLDER / f"{config['id']}.json"
    descriptor = persist(FOLDER / f"{config['id']}-series-references.jsonl.gz", references)
    result = {"source_sha256": config["inputs"][config["pdf"]], "pages": len(pages),
              "pages_with_series_links": len({row["page"] for row in references}),
              "series_reference_count": len(references), "unique_series_links": len(unique),
              "repeated_series_links": sum(count > 1 for count in unique.values()),
              "recognized_article_column_headings": article_heads,
              "issues": issues, "verified_probes": config["probes"], "series_evidence": descriptor,
              "training_eligible": False, "individual_product_ids_assigned": 0,
              "scope": "Printed catalogue series links and extracted article-column headings.",
              "seconds": monotonic() - started}
    write_json(output, result)
    update_current(phase=f"Separated {len(unique)} Festo catalogue series links from article IDs",
                   hill_metrics={"unique series links": len(unique), "recognized article columns": len(article_heads)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
