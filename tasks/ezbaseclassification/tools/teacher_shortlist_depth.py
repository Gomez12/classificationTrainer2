"""Locate lexical shortlist misses by replaying a verified development panel at greater depths."""

import argparse
import os
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_title_shortlist import Catalog, ProductSearch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")

    if os.environ.get("PYTHONHASHSEED") != str(config["hash_seed"]):
        raise ValueError("Set the configured hash seed before replaying retrieval")

    started = perf_counter()
    source = read_json(ROOT / config["paired_evaluation"])
    catalog = Catalog(ROOT / config["catalog"])
    if catalog.version != source["catalog"]:
        raise ValueError("The narrow and wide results require the same catalog")
    search = ProductSearch(catalog)
    index_seconds = perf_counter() - started
    scoring_start = perf_counter()
    evidence = []
    for row in source["results"]:
        expected = row["expected"]
        if not expected:
            continue
        query = f"{row['title']} | {row['evidence']}"
        paths = [path for path, _ in search.retrieve(query, max(config["depths"]), row["language"])]
        previous = row["outcomes"]["joint"]["paths"]
        evidence.append({key: row[key] for key in ("id", "panel", "language", "expected", "title")}
                        | {"rank": paths.index(expected) + 1 if expected in paths else None,
                           "previous_rank": row["outcomes"]["joint"]["rank"],
                           "same_prefix": paths[:8] == previous,
                           "same_membership": set(paths[:8]) == set(previous)})
    scoring_seconds = perf_counter() - scoring_start
    panels = {}
    for name in ("overall", *source["panels"]):
        match = [row for row in evidence if name == "overall" or row["panel"] == name]
        panels[name] = {"eligible": len(match), "recall_counts": {
            str(depth): sum(row["rank"] is not None and row["rank"] <= depth for row in match)
            for depth in config["depths"]}}
    write_json(ROOT / config["output"], {"catalog": catalog.version, "panels": panels, "evidence": evidence,
                                         "paired_cases": len(evidence), "prefix_matches": sum(row["same_prefix"] for row in evidence),
                                         "membership_matches": sum(row["same_membership"] for row in evidence),
                                         "paired_cases_per_minute": len(evidence) * 60 / (index_seconds + scoring_seconds),
                                         "index_seconds": index_seconds, "scoring_seconds": scoring_seconds})


if __name__ == "__main__":
    main()
