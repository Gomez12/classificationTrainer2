"""Measure protected semantic completion at a fixed 200 catalog choices."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_semantic_family_index import representations
from hill_semantic_leaf_index import leaf_text
from runtime.retrieval import ProductSearch
from teacher_wide_numeric import Catalog, SemanticModel, WIDTH
from teacher_wide_retrieval import candidate_policies, views


def make_vectors(model, catalog, locales, batch_size, middle_layer):
    references = []
    mids, ends = [], []
    all_paths = sorted(catalog.leaves)
    for language in locales:
        for index in range(0, len(all_paths), batch_size):
            batch = all_paths[index:index + batch_size]
            texts = [leaf_text(catalog, path, language) for path in batch]
            middle, final = representations(model, texts, middle_layer=middle_layer, max_tokens=44)
            references.extend((path, language) for path in batch)
            mids.append(middle.astype(np.float16))
            ends.append(final.astype(np.float16))
        print(f"Encoded {len(all_paths)} level-four paths for {language}", flush=True)
    return references, np.concatenate(mids), np.concatenate(ends)


def augmented_menus(baseline, neighbors, width):
    if len(baseline) != width:
        raise ValueError("Baseline does not have the required breadth")
    added = [path for path in neighbors if path not in baseline]
    return {str(keep): list(dict.fromkeys(baseline[:keep] + added + baseline))[:width]
            for keep in (140, 170, 185)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    if config["width"] != WIDTH:
        raise ValueError("The numeric policy requires 200")
    start = perf_counter()
    output = ROOT / config["output"]
    catalog = Catalog(ROOT / config["catalog"])
    search = ProductSearch(catalog)
    ref = config["models"][0]
    model = SemanticModel(ROOT / ref["download_path"], ref, device="cuda")
    model.model.eval()
    torch = model.torch
    index = output.with_name(output.stem + "-catalog-vectors.npz")
    vectors, mid, end = make_vectors(model, catalog, config["locales"], config["batch_size"], config["middle_layer"])
    np.savez(index, paths=np.asarray([row[0] for row in vectors]), locales=np.asarray([row[1] for row in vectors]),
             middle=mid, final=end)
    index_record = {"path": index.relative_to(ROOT).as_posix(), "sha256": digest(index),
                    "records": len(vectors)}
    index_seconds = perf_counter() - start
    matrix_middle = torch.from_numpy(mid).to(model.device)
    matrix_final = torch.from_numpy(end).to(model.device)
    reports = {}
    count = 0
    for name, panel in config["panels"].items():
        results = {key: Counter() for key in ("reference", "140", "170", "185")}
        boards = {key: [] for key in results}
        changes = []
        cases = read_json(ROOT / panel["path"])
        for row in cases:
            expected = row["expected"]
            baseline = (row["paths"] if panel["policy"] == "protected_fusion" else
                        candidate_policies(row, catalog, search, config["seed"])["protected_fusion"])
            title, detail = views(row)
            text = f"{title}. {detail}" if title and detail else row["evidence"]
            first, last = representations(model, [text[:520]], middle_layer=config["middle_layer"], max_tokens=96)
            q0 = torch.from_numpy(first[0].astype(np.float16)).to(model.device)
            q1 = torch.from_numpy(last[0].astype(np.float16)).to(model.device)
            raw = (matrix_middle @ q0 + matrix_final @ q1) * 0.5
            positions = raw.topk(350).indices.tolist()
            nearest = list(dict.fromkeys(vectors[position][0] for position in positions))
            menus = {"reference": baseline, **augmented_menus(baseline, nearest, WIDTH)}
            for name_arm, menu in menus.items():
                boards[name_arm].append({**row, "paths": menu})
                if expected:
                    results[name_arm].update(eligible=1, exact=expected in menu,
                                             gains=expected in menu and expected not in baseline,
                                             losses=expected in baseline and expected not in menu)
            if expected and any((expected in baseline) != (expected in menu) for menu in menus.values()):
                changes.append({"id": row["id"], "expected": expected,
                                "offered": [option for option, menu in menus.items() if expected in menu]})
        manifests = {}
        for key, values in boards.items():
            path = output.with_name(output.stem + f"-{name.replace(' ', '-')}-{key}.json")
            write_json(path, values)
            manifests[key] = {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}
        reports[name] = {"counts": results, "boards": manifests, "changes": changes}
        count += len(cases)
        elapsed = perf_counter() - start
        write_json(output, {"width": WIDTH, "panels": reports, "model": ref["id"],
                             "vector_index": index_record,
                             "index_seconds": index_seconds, "paired_cases": count,
                             "paired_cases_per_minute": 60 * count / elapsed, "seconds": elapsed})


if __name__ == "__main__":
    main()
