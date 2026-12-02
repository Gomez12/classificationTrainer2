"""Prepare protected 200-path training menus for the selected retrieval policy."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.retrieval import ProductSearch
from teacher_wide_numeric import Catalog, WIDTH, panel_rows
from teacher_wide_retrieval import candidate_policies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    search = ProductSearch(catalog)
    exclude = read_json(ROOT / config["exclusions"])
    guarded = set(exclude["family_ids"])
    for panel in config["protected_panels"]:
        guarded.update(row["expected"].rsplit("/", 1)[0] for row in panel_rows(ROOT / panel) if row["expected"])
    allowed = {leaf for leaf in catalog.leaves if leaf.rsplit("/", 1)[0] not in guarded}
    allowed.difference_update(exclude["blocked_leaves"])
    source = read_json(ROOT / config["training"])
    output = []
    changed = 0
    for row in source:
        target, leaf, locale = row["target"], row["source_leaf"], row["language"]
        alt = candidate_policies(row, catalog, search, config["seed"])[config["retrieval_policy"]]
        pool = dict.fromkeys([*alt, *row["paths"]])
        menu = [path for path in pool if path in allowed and path != leaf
                and catalog.nodes[path][locale] != catalog.nodes[leaf][locale]]
        if target:
            menu = menu[:WIDTH - 1]
            menu.insert(target - 1, leaf)
        elif len(menu) < WIDTH:
            reserves = sorted(path for path in allowed - set(menu) - {leaf}
                              if catalog.nodes[path][locale] != catalog.nodes[leaf][locale])
            menu += Random(f"{config['seed']}|{row['id']}").sample(reserves, WIDTH - len(menu))
        menu = menu[:WIDTH]
        if len(menu) != WIDTH or len(set(menu)) != WIDTH or not set(menu) <= allowed:
            raise ValueError("Protected evaluation labels or malformed training menu")
        if bool(target) != (leaf in menu) or (target and menu[target - 1] != leaf):
            raise ValueError("The previous answer changed during the menu remix")
        changed += menu != row["paths"]
        output.append({**row, "paths": menu})
    path = ROOT / config["output"]
    write_json(path, output)
    write_json(path.with_name(path.stem + "-manifest.json"), {
        "candidate_count": WIDTH, "cases": len(output), "changed_menus": changed,
        "native_groups": sum(row["origin"] == "supplier" for row in output),
        "languages": Counter(row["language"] for row in output), "policy": config["retrieval_policy"],
        "sha256": digest(path), "seconds": perf_counter() - started,
    })


if __name__ == "__main__":
    main()
