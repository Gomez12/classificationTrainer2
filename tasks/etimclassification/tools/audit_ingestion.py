"""Sample the deterministic input readers without loading model weights."""

from collections import Counter, defaultdict
from contextlib import closing
from itertools import islice
from csv import Error as CsvError
import json
from pathlib import Path
from time import monotonic
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from defusedxml.common import DefusedXmlException

from runtime.infer import source_records
from tools.prepare_cases import ARTIFACTS


def main():
    root = Path("input")
    results = []
    layouts = defaultdict(Counter)
    totals = Counter()
    start = monotonic()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink() or path.name.startswith("."):
            continue
        relative = path.relative_to(root).as_posix()
        counts = Counter()
        try:
            with closing(source_records(path)) as stream:
                for row in islice(stream, 12):
                    counts["records_with_id"] += bool(row.get("product_id"))
                    counts["records_with_evidence"] += any(row.get("evidence", {}).values())
                    counts["unreadable_records"] += not row.get("product_id")
            status = "sampled" if counts["records_with_id"] else "no_product_rows"
            error = None
        except (ValueError, OSError, RuntimeError, ParseError, CsvError, BadZipFile, DefusedXmlException) as problem:
            status = "unsupported_or_unreadable"
            error = str(problem)
        record = {"path": relative, "status": status, **counts}
        if error:
            record["reason"] = error
        results.append(record)
        label = path.suffix.lower() or "(none)"
        layouts[label].update(Counter({status: 1, **counts}))
        totals.update(Counter({status: 1, **counts}))
    summary = {"files": len(results), "rows_per_file": 12, "seconds": monotonic() - start,
               "totals": totals, "layouts": layouts, "sources": results}
    (ARTIFACTS / "ingestion-audit.json").write_text(json.dumps(summary, ensure_ascii=True, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "sources"}, indent=2))


if __name__ == "__main__":
    main()
