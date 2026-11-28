"""Verify reviewed Würth catalogue rows with printed metric article numbers."""

from unittest.mock import patch

import hill_reviewed_mechanical_pdf_articles as reviewed
from hill_downloaded_pdf_wurth_threads import ARTICLES


def verify_wurth_cell(page, record):
    if record["kind"] != "printed Würth article number":
        return False
    line = page.splitlines()[record["line"] - 1]
    start = record["column"] - 1
    match = ARTICLES.match(line, start)
    return bool(match and match[1] == record["product_id"])


if __name__ == "__main__":
    with patch.object(reviewed, "verify_cell", verify_wurth_cell):
        reviewed.main()
