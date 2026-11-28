"""Measure two observed spreadsheet product-name headers on frozen exports."""

import sys
from unittest.mock import patch

from hill_downloaded_input_profile import main
from teacher import RELEASE


if __name__ == "__main__":
    sys.path.insert(0, str(RELEASE))
    from tasks.ezbaseclassification.deliverables.agenttrained.runtime.downloaded_supplier import TEXT_HEADERS

    with patch.dict(TEXT_HEADERS, {"productnaam": "Name", "proname": "Name"}):
        main()
