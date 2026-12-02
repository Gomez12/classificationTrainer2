"""Audit the exact-path rank inside frozen 200-choice menus without rescoring them."""

import argparse
from collections import Counter
from pathlib import Path

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_wide_numeric import WIDTH


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    if config["width"] != WIDTH or WIDTH not in config["prefixes"]:
        raise ValueError("This is a rank audit of frozen menus with the full 200 choices")

    panels = {}
    for name, path in config["panels"].items():
        records = read_json(ROOT / path)
        counts = Counter()
        by_format = {}
        beyond_early = []
        for row in records:
            menu, expected = row["paths"], row["expected"]
            if len(menu) != WIDTH or len(set(menu)) != WIDTH:
                raise ValueError("The benchmark cannot be audited with a changing candidate width")
            if not expected:
                continue
            rank = menu.index(expected) + 1 if expected in menu else WIDTH + 1
            hits = {"eligible": 1, **{f"at_{N}": rank <= N for N in config["prefixes"]}}
            counts.update(hits)
            by_format.setdefault(row.get("format", row.get("source_shape", "other")), Counter()).update(hits)
            if 8 < rank <= WIDTH and len(beyond_early) < 6:
                beyond_early.append({"id": row["id"], "exact_path": expected, "rank": rank})
        panels[name] = {"counts": counts, "formats": by_format, "examples_after_eight": beyond_early}
    write_json(ROOT / config["output"], {"width": WIDTH, "scope": "Candidate list rank audit only",
                                         "prefixes": config["prefixes"], "panels": panels})


if __name__ == "__main__":
    main()
