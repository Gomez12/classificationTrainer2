"""Sample the deterministic input readers without loading model weights."""

import argparse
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
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rows", type=int, default=12)
    cli.add_argument("--output", default="ingestion-audit")
    args = cli.parse_args()
    if args.rows < 1 or Path(args.output).name != args.output:
        cli.error("Use a positive sample size and an artifact basename")
    root = Path("input")
    results = []
    layouts = defaultdict(Counter)
    totals = Counter()
    locales = Counter()
    start = monotonic()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink() or path.name.startswith("."):
            continue
        relative = path.relative_to(root).as_posix()
        counts = Counter()
        language_counts = Counter()
        groups = set()
        try:
            with closing(source_records(path)) as stream:
                for row in islice(stream, args.rows):
                    counts["records_with_id"] += bool(row.get("product_id"))
                    counts["records_with_evidence"] += any(row.get("evidence", {}).values())
                    counts["unreadable_records"] += not row.get("product_id")
                    if row.get("product_id"):
                        groups.add(row.get("group_id") or row["product_id"])
                        language_counts.update(locale or "und" for locale, value in row.get("evidence", {}).items()
                                               if value)
            status = "sampled" if counts["records_with_id"] else "no_product_rows"
            error = None
        except (ValueError, OSError, RuntimeError, ParseError, CsvError, BadZipFile, DefusedXmlException) as problem:
            status = "unsupported_or_unreadable"
            error = str(problem)
        counts["within_file_groups"] = len(groups)
        locales.update(language_counts)
        record = {"path": relative, "status": status, "locales": language_counts, **counts}
        if error:
            record["reason"] = error
        results.append(record)
        label = path.suffix.lower() or "(none)"
        layouts[label].update(Counter({status: 1, **counts}))
        totals.update(Counter({status: 1, **counts}))
    summary = {"files": len(results), "rows_per_file": args.rows, "seconds": monotonic() - start,
               "totals": totals, "layouts": layouts, "locales": locales, "sources": results}
    (ARTIFACTS / (args.output + ".json")).write_text(json.dumps(summary, ensure_ascii=True, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "sources"}, indent=2))


if __name__ == "__main__":
    main()
