"""Compare a broader, observed supplier article-number shape on the same PDF table."""

import re
from unittest.mock import patch

import hill_downloaded_pdf_prices as prices


if __name__ == "__main__":
    base_number = "([0-9]{6})"
    observed_number = "([0-9]{6}|[A-Z][0-9]{5})"
    if prices.PRICE_ROW.pattern.count(base_number) != 1:
        raise ValueError("The reference article-number field changed")
    pattern = re.compile(prices.PRICE_ROW.pattern.replace(base_number, observed_number))
    with patch.object(prices, "PRICE_ROW", pattern):
        prices.main()
