"""Freeze a deduplicated sample of downloaded articles for catalog suitability review."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
from pathlib import Path
import sys
from time import monotonic
from unicodedata import normalize

from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from teacher import FOLDER, PROGRESS, RELEASE, update_current


def is_descriptive(evidence):
    return any(field.partition(": ")[0] in {"Name", "Description"} for field in evidence.split(" | "))


def sample_rows(rows, source_profiles, cap, seed):
    usable = defaultdict(list)
    excluded = Counter()
    for row in rows:
        if not row["product_id"] or row["reason"] or not is_descriptive(row["evidence"]):
            excluded["missing article or description"] += 1
            continue
        source = source_profiles[row["file"]]
        group = row["supplier_group"], normalize("NFC", row["product_id"].strip())
        identity = sha256(f"{seed}|{group[0]}|{group[1]}".encode()).hexdigest()
        key = (row["supplier_group"], source["format"], row["language"])
        usable[key].append((identity, row["file"], row["location"], row))
    queues = {key: deque(sorted(items, key=lambda item: item[:3])) for key, items in usable.items()}
    pending = deque(sorted(queues))
    seen, selected = set(), []
    while pending and len(selected) < cap:
        key = pending.popleft()
        candidates = queues[key]
        while candidates:
            identity, _, _, row = candidates.popleft()
            if identity not in seen:
                seen.add(identity)
                format_name = source_profiles[row["file"]]["format"]
                selected.append({**row, "id": f"downloaded-review-{identity[:24]}", "source_format": format_name,
                                 "source_group_sha256": identity})
                break
            excluded["repeated product id in supplier scope"] += 1
        if candidates:
            pending.append(key)
    return selected, excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=25)
    profile = read_json(ROOT / config["profiles"]["path"])
    if digest(ROOT / config["profiles"]["path"]) != config["profiles"]["sha256"]:
        raise ValueError("The new input profile changed after registration")
    rows, excluded = sample_rows(normalized_rows(profile["sample"]), profile["files"], config["target"], config["seed"])
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    index, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    measurements = Counter()

    def review_rows():
        for row in rows:
            if monotonic() >= stop:
                break
            choices = candidate_menus(row, menu_views(index, row, terms, evidence_terms), lexical, roles, product_fields)
            menu = choices["fused_eight"]
            measurements["records"] += 1
            measurements["any candidates"] += bool(menu)
            measurements["valid choices"] += len(menu) == len(set(menu)) and all(path in catalog.nodes for path in menu)
            yield {**row, "menu": menu, "expected": None, "label_status": "awaiting independent review"}

    panel = persist(FOLDER / f"{config['id']}-unreviewed-candidates.jsonl.gz", review_rows())
    if not panel["records"]:
        raise ValueError("The source sample supplied no reviewable article records")
    sampled = rows[:panel["records"]]
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"catalog": catalog.version, "panel": panel, "planned": len(rows), "counts": measurements,
                      "by_supplier": Counter(row["supplier_group"] for row in sampled),
                      "by_format": Counter(row["source_format"] for row in sampled),
                      "by_language": Counter(row["language"] for row in sampled), "sample_exclusions": excluded,
                      "label_status": "unreviewed, including sources whose articles may lie outside the EZ-base scope",
                      "seconds": monotonic() - started})
    update_current(phase=f"Prepared {panel['records']} distinct downloaded articles for catalog suitability review",
                   hill_metrics=dict(measurements), device="cpu",
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)})


if __name__ == "__main__":
    main()
