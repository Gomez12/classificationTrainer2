"""Compare joint evidence retrieval with a fixed title boost on matched development cases."""

import argparse
from collections import Counter
import csv
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.catalog import Catalog
from runtime.retrieval import ProductSearch


def panel(path, name):
    with path.open(encoding="utf-8", newline="") as stream:
        for index, row in enumerate(csv.DictReader(stream, delimiter="\t"), 1):
            if row.get("split", "development") == "development":
                yield {"id": f"{name}-{index}", **row, "panel": name}


def compare(search, row, limit):
    title, evidence, language = row["title"], row["evidence"], row["language"]
    joint = dict(search.retrieve(f"{title} | {evidence}", limit, language))
    title_only = dict(search.retrieve(title, limit, language))
    reranked = sorted(joint.keys() | title_only.keys(),
                      key=lambda path: (-(joint.get(path, 0) + 0.5 * title_only.get(path, 0)), path))
    return {"joint": list(joint)[:8], "title_boost": reranked[:8]}


def measure(results):
    eligible = [row for row in results if row["expected"]]
    records = {}
    for method in ("joint", "title_boost"):
        ranks = Counter(row["outcomes"][method]["rank"] for row in eligible)
        records[method] = {
            "eligible": len(eligible), "top_1": ranks[1],
            "top_8": sum(count for rank, count in ranks.items() if rank is not None),
            "controls_with_candidates": sum(bool(row["outcomes"][method]["paths"])
                                            for row in results if not row["expected"]),
        }
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    options = parser.parse_args()
    config = read_json(options.config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    begin = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    search = ProductSearch(catalog)
    index_seconds = perf_counter() - begin
    panels = {name: list(panel(ROOT / path, name)) for name, path in config["panels"].items()}
    positive_families = [row["expected"].rsplit("/", 1)[0]
                         for cases in panels.values() for row in cases if row["expected"]]
    if len(positive_families) != len(set(positive_families)):
        raise ValueError("Catalog families repeat across this independence panel")
    results = []
    scoring_start = perf_counter()
    for cases in panels.values():
        for row in cases:
            expected = row["expected"]
            if expected and expected not in catalog.leaves:
                raise ValueError(f"Unknown level-4 label: {expected}")
            row["outcomes"] = {
                name: {"rank": paths.index(expected) + 1 if expected in paths else None, "paths": paths}
                for name, paths in compare(search, row, config["retrieval_limit"]).items()
            }
            if expected:
                row["catalog_path"] = catalog.labels(expected, row["language"])
            results.append(row)
    scoring_seconds = perf_counter() - scoring_start
    write_json(ROOT / config["output"], {
        "catalog": catalog.version, "results": results, "overall": measure(results),
        "panels": {name: measure(cases) for name, cases in panels.items()},
        "independent_exact_families": len(positive_families), "paired_cases": len(results),
        "paired_cases_per_minute": len(results) * 60 / (index_seconds + scoring_seconds),
        "index_seconds": index_seconds, "scoring_seconds": scoring_seconds,
    })


if __name__ == "__main__":
    main()
