"""Freeze disjoint physically parsed development and confirmation families."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.retrieval import ProductSearch
from teacher_context_prior import verify
from teacher_wide_breadth_dataset import balanced, physical_panel, unique_paths
from teacher_wide_numeric import Catalog, WIDTH, add_reserves
from teacher_wide_retrieval import candidate_policies


def freeze_independent_panels(config):
    verify(config)
    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    plan = read_json(ROOT / config["split_plan"])
    held = set(plan["fresh_evaluation_pool"])
    training = set(plan["training_families"])
    if held & training:
        raise ValueError("Training overlaps the independent evaluation pool")
    folder = ROOT / config["directory"]
    by_family = defaultdict(list)
    universe = sorted(catalog.leaves)
    for leaf in universe:
        if (family := leaf.rsplit("/", 1)[0]) in held:
            by_family[family].append(leaf)
    unique = unique_paths(catalog)
    search = ProductSearch(catalog)
    manifests = {}
    for name, limits in config["boards"].items():
        ordered = balanced(held, limits["seed"])
        rows = physical_panel(catalog, name, ordered, by_family, unique, limits["eligible"], limits["controls"], limits["seed"])
        for row in rows:
            lexical = [path for path, _ in search.retrieve(row["evidence"], WIDTH, row["language"])]
            row["paths"] = add_reserves(lexical, universe, Random(row["id"]))
            row["paths"] = candidate_policies(row, catalog, search, limits["seed"])["protected_fusion"]
        groups = {row["family"] for row in rows}
        if len(rows) != len(groups) or groups & training:
            raise ValueError("A Golden Synthetic family is duplicated or training-eligible")
        available = [row["expected"] for row in rows if row["expected"]]
        held.difference_update(groups)
        path = folder / f"{name}.json"
        write_json(path, rows)
        manifest = {
            "id": name, "path": path.relative_to(ROOT).as_posix(), "sha256": digest(path),
            "cases": len(rows), "eligible": len(available), "controls": len(rows)-len(available),
            "candidate_available": sum(row["expected"] in row["paths"] for row in rows if row["expected"]),
            "families": len(groups), "branches": len({family.split("/")[0] for family in groups}),
            "languages": Counter(row["language"] for row in rows), "formats": Counter(row["format"] for row in rows),
            "split": name.rsplit("-", 1)[-1], "training_eligible": False,
            "scope": "Catalog-grounded Golden Synthetic authorship and physical supplier-format parser round trip.",
        }
        write_json(folder / f"{name}-manifest.json", manifest)
        manifests[name] = manifest
    write_json(folder / "results.json", {"panels": manifests, "seconds": perf_counter()-started})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    freeze_independent_panels(read_json(parser.parse_args().config))


if __name__ == "__main__":
    main()
