"""Read replacement-kit part rows with separate Würth and Safecross identities."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from hill_reviewed_pdf_products import extract_pages, fold
from hill_wurth_oem_article_links import ARTICLE
from teacher import FOLDER, update_current


HEADER = re.compile(r"(?P<name>\bDescription) {2,}(?P<article>Art\. No\.) {2,}"
                    r"(?P<partner>Safecross P\. No\.) {2,}(?P<quantity>Kit Qty\.) {2,}Reorder Qty\.")
PARTNER = re.compile(r"(?<!\S)[0-9]{4,6}(?!\S)")
QUANTITY = re.compile(r"(?<!\S)[0-9]+(?!\S)")


def component_rows(page, issues):
    heading = None
    for number, line in enumerate(page.splitlines(), 1):
        if verified := HEADER.search(line):
            heading = verified
            issues["supported component headings"] += 1
            continue
        if not line.strip():
            heading = None
        if heading is None:
            continue
        articles = [hit for hit in ARTICLE.finditer(line) if abs(hit.start() - heading.start("article")) <= 4]
        if not articles:
            continue
        if len(articles) != 1:
            issues["ambiguous article cell"] += 1
            continue
        article, = articles
        partner = [hit for hit in PARTNER.finditer(line, article.end())
                   if abs(hit.start() - heading.start("partner")) <= 4]
        quantity = [hit for hit in QUANTITY.finditer(line, article.end())
                    if abs(hit.start() - heading.start("quantity")) <= 4]
        caption = " ".join(line[max(0, heading.start("name")-2):article.start()].split())
        if len(partner) != 1 or len(quantity) != 1 or not caption:
            issues["article row with unresolved context cell"] += 1
            continue
        partner, = partner
        quantity, = quantity
        yield {"product_id": article[0], "partner_part": partner[0], "description": caption,
               "kit_quantity": int(quantity[0]), "line": number, "column": article.start() + 1}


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
    rows = [{"page": page, **row} for page, text in enumerate(pages, 1) for row in component_rows(text, issues)]
    by_id, by_partner = defaultdict(list), defaultdict(set)
    for row in rows:
        by_id[row["product_id"]].append(row)
        by_partner[row["partner_part"]].add(row["product_id"])
    checked = []
    for expected in config["probes"]:
        matches = [row for row in by_id[expected["product_id"]] if row["page"] == expected["page"]
                   and row["partner_part"] == expected["partner_part"]]
        if len(matches) != 1 or fold(matches[0]["description"]) != fold(expected["description"]):
            raise ValueError(f"Missing separately reviewed kit component {expected['product_id']}")
        checked.extend(matches)
    output = FOLDER / f"{config['id']}.json"
    artifact = persist(FOLDER / f"{config['id']}-printed-kit-components.jsonl.gz", rows)
    result = {"source_sha256": config["inputs"][config["pdf"]], "page_count": len(pages),
              "pages_with_rows": len({row["page"] for row in rows}), "row_count": len(rows),
              "distinct_wurth_article_ids": len(by_id), "distinct_partner_ids": len(by_partner),
              "articles_in_multiple_kit_quantities": sum(len({row["kit_quantity"] for row in items}) > 1
                                                        for items in by_id.values()),
              "partner_ids_with_multiple_wurth_ids": {key: sorted(ids) for key, ids in by_partner.items()
                                                       if len(ids) > 1},
              "wurth_ids_with_multiple_partner_ids": {key: sorted({row["partner_part"] for row in items})
                                                      for key, items in by_id.items()
                                                      if len({row["partner_part"] for row in items}) > 1},
              "verified_probes": checked, "issues": issues, "row_evidence": artifact,
              "training_eligible": False, "seconds": monotonic() - started}
    write_json(output, result)
    update_current(phase=f"Verified {len(rows):,} printed component rows in Würth first-aid kit tables",
                   hill_metrics={"printed article IDs": len(by_id), "kit component rows": len(rows)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
