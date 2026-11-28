"""Archive reviewed differences between descriptions for the same printed Würth ID."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from hill_reviewed_pdf_products import extract_pages, fold
from hill_wurth_described_article_columns import article_rows
from teacher import FOLDER, update_current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    grouped = defaultdict(list)
    for row in normalized_rows(config["printed_rows"]):
        grouped[row["product_id"]].append(row)
    conflicts = {ident: rows for ident, rows in grouped.items()
                 if len({fold(row["description"]) for row in rows}) > 1}
    plan = config["decisions"]
    identifiers = [ident for decision in plan for ident in decision["identifiers"]]
    if len(identifiers) != len(set(identifiers)) or set(identifiers) != conflicts.keys():
        raise ValueError("Review decisions must cover every repeated description ID exactly once")

    pages = extract_pages(ROOT / config["pdf"])
    page_indices = {row["page"] for rows in conflicts.values() for row in rows}
    reparsed = {index: {(row["product_id"], row["line"]): row
                        for row in article_rows(pages[index - 1], Counter())}
                for index in page_indices}
    ledger = []
    for decision in plan:
        for ident in decision["identifiers"]:
            rows = conflicts[ident]
            for row in rows:
                observed = reparsed[row["page"]].get((ident, row["line"]))
                if observed != {key: item for key, item in row.items() if key != "page"}:
                    raise ValueError(f"Original printed row no longer matches: {ident}")
            ledger.append({"product_id": ident, "disposition": decision["disposition"],
                           "reason": decision["reason"], "rows": rows})
    result = FOLDER / f"{config['id']}.json"
    counts = Counter(row["disposition"] for row in ledger)
    write_json(result, {"records": persist(result.with_suffix(".jsonl.gz"), ledger), "counts": counts,
                        "article_ids_reviewed": len(ledger), "printed_pages_reviewed": len(page_indices),
                        "source_rows_verified": sum(len(row["rows"]) for row in ledger),
                        "training_eligible": False, "seconds": monotonic() - started})
    update_current(phase=f"Reconciled repeated descriptions for {len(ledger)} printed IDs",
                   hill_metrics=dict(counts), device="cpu",
                   provenance={"path": result.relative_to(ROOT).as_posix(), "sha256": digest(result)})


if __name__ == "__main__":
    main()
