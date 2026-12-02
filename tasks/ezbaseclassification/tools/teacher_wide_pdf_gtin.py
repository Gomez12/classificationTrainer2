"""Profile printed German catalog article identities with checked GTINs."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
from time import perf_counter

from pypdf import PdfReader

from framework.methodology.state import ROOT, digest, read_json, write_json


GTIN_LINE = re.compile(r"[0-9](?:\s*[0-9]){12}")
DIMENSION = re.compile(r"^(?:M\s*)?\d+(?:[,.]\d+)?(?:\s*[x×/]\s*\d+|\s+)", re.IGNORECASE)
ARTICLE = re.compile(r"^Artikel\s+(\d{3,7})$")


def valid_gtin(value):
    digits = list(map(int, value))
    return sum(value * (3 if index % 2 else 1) for index, value in enumerate(digits)) % 10 == 0


def profile(reader):
    records = defaultdict(list)
    counts = Counter()
    pages = []
    for page_number, page in enumerate(reader.pages, 1):
        lines = [value.strip() for value in page.extract_text().splitlines() if value.strip()]
        heading_codes = list(dict.fromkeys(match[1] for value in lines if (match := ARTICLE.fullmatch(value))))
        page_count = Counter()
        for index, line in enumerate(lines):
            if not GTIN_LINE.fullmatch(line):
                continue
            gtin = "".join(line.split())
            page_count["gtin_shaped_lines"] += 1
            if not valid_gtin(gtin):
                page_count["invalid_check_digit"] += 1
                continue
            page_count["valid_gtin_line"] += 1
            dimension = lines[index - 1] if index else ""
            if not DIMENSION.match(dimension) or GTIN_LINE.fullmatch(dimension):
                page_count["dimension_not_verified"] += 1
                continue
            page_count["paired_dimension_rows"] += 1
            records[gtin].append({"page": page_number, "dimensions_and_pack": dimension,
                                  "heading_group_on_page": heading_codes[0] if len(heading_codes) == 1 else None})
        page_count["page_has_text"] = bool(lines)
        page_count["page_has_paired_rows"] = page_count["paired_dimension_rows"] > 0
        counts.update(page_count)
        pages.append({"page": page_number, "group_codes_on_page": heading_codes, "counts": page_count})

    stable = []
    for gtin, hits in records.items():
        if len({item["dimensions_and_pack"] for item in hits}) != 1:
            counts["dimension_conflicts"] += 1
            continue
        stable.append({"gtin": gtin, "language": "de", "page_matches": hits, "classification": None})
    counts["verified_unique_gtins"] = len(stable)
    return pages, stable, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    started = perf_counter()
    pages, articles, counts = profile(PdfReader(ROOT / config["pdf"]))
    output = ROOT / config["output"]
    table = output.with_name(output.stem + "-unlabeled-articles.json")
    write_json(table, articles)
    write_json(output, {"scope": "Native PDF identity and dimension recovery", "language": "de",
                        "counts": counts, "pages": len(pages), "page_profile": pages,
                        "group_codes_printed": len({value for page in pages for value in page["group_codes_on_page"]}),
                        "source_articles": {"path": table.relative_to(ROOT).as_posix(), "sha256": digest(table)},
                        "verified_labels": 0, "training_eligible": False, "seconds": perf_counter() - started})


if __name__ == "__main__":
    main()
