"""Read SKU cells marked as popular items on pages with the printed legend."""

from unittest.mock import patch

import hill_downloaded_pdf_article_tables as tables
from hill_downloaded_pdf_article_tables import skf_rows


def include_marked_items(lines, issues):
    if any(line.strip() == "▶ Popular item" for line in lines):
        lines = [line.replace("▶ ", "  ", 1) for line in lines]
    yield from skf_rows(lines, issues)


if __name__ == "__main__":
    with patch.object(tables, "skf_rows", include_marked_items):
        tables.main()
