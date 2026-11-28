"""Verify manually reviewed articles from the additional printed source layouts."""

from unittest.mock import patch

import hill_reviewed_mechanical_pdf_articles as reviewed
from hill_knipex_printed_gtin_profile import PREFIX, SUFFIX
from hill_wurth_oem_article_links import ARTICLE


def verify_printed_cell(page, record):
    line = page.splitlines()[record["line"] - 1]
    start = record["column"] - 1
    if record["kind"] == "printed kit component":
        match = ARTICLE.match(line, start)
        return bool(match and match[0] == record["product_id"]
                    and " ".join(line[:start].split()) == record["description"])
    if record["kind"] in {"printed part number and GTIN", "printed part, international code and GTIN"}:
        end = record["suffix_column"] - 1
        suffix = SUFFIX.match(line, end)
        printed = " ".join(line[start:end].split())
        expected = record["product_id"]
        if code := record.get("international_code"):
            expected = f"{expected} {code}"
        return bool(suffix and PREFIX + suffix[0] == record["gtin"] and printed == expected)
    return False


if __name__ == "__main__":
    with patch.object(reviewed, "verify_cell", verify_printed_cell):
        reviewed.main()
