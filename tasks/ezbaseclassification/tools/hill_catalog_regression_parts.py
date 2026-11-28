"""Freeze broad regression batches after checking actual catalog labels and options."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs
from teacher import FOLDER, RELEASE, update_current


def comparison_panel(manifest, older, current):
    source = {row["id"]: row for row in normalized_rows(manifest["panel"])}
    menus = {row["id"]: row["menus"]["fused_eight"] for row in normalized_rows(manifest["menus"])}
    if source.keys() != menus.keys() or len(source) != manifest["families"]:
        raise ValueError("The protected evidence and menu manifests differ")
    current_paths = set(current.leaves)
    stats = Counter()
    records = []
    for key, case in source.items():
        target = case["expected"]
        options = menus[key]
        if len(set(options)) != len(options) or len(options) != 8 or set(options) - current_paths:
            raise ValueError(f"The planned broad options are no longer valid for {key}")
        if target and (target not in options or older.labels(target, case["fixture_language"])
                       != current.labels(target, case["fixture_language"])):
            raise ValueError(f"The frozen expected class changed in the current catalog for {key}")
        for path in options:
            stats["menu entries"] += 1
            stats["menu entries with changed catalog labels"] += any(
                older.labels(path, locale) != current.labels(path, locale) for locale in ("nl-NL", "de", "en", "fr"))
        records.append({**case, "menu": options, "scope_evidence": case["kind"]})
    return records, stats


def batch_parts(records, count):
    strata = defaultdict(list)
    for row in records:
        strata[row["kind"], row["fixture_language"], row["format"]].append(row)
    batches = [[] for _ in range(count)]
    offset = 0
    for _, rows in sorted(strata.items()):
        for row in rows:
            batches[offset % count].append(row)
            offset += 1
    return batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    manifest = read_json(ROOT / config["manifest"])
    older_path = ROOT / config["original_catalog"]
    if digest(older_path) != manifest["catalog_sha256"]:
        raise ValueError("The source catalog differs from the frozen panel manifest")
    older = Catalog(older_path)
    current = Catalog(ROOT / config["current_catalog"])
    records, counts = comparison_panel(manifest, older, current)
    checkpoint = verify_checkpoint(config["adapter"])
    verify_panel_exposure({row["id"]: row for row in records}, checkpoint)
    if len({row["group"] for row in records}) != manifest["families"]:
        raise ValueError("The broad regression panel repeats a family")
    parts = {str(index): {"panel": persist(FOLDER / f"{config['id']}-{index}.jsonl.gz", part),
                          "kinds": Counter(case["kind"] for case in part),
                          "languages": Counter(case["fixture_language"] for case in part),
                          "formats": Counter(case["format"] for case in part)}
             for index, part in enumerate(batch_parts(records, config["parts"]), start=1)}
    report = FOLDER / f"{config['id']}.json"
    write_json(report, {"catalog": current.version, "original_catalog": older.version, "families": len(records),
                        "counts": counts, "parts": parts, "seconds": monotonic() - started})
    update_current(phase=f"Verified {len(records)} protected product families against the refreshed catalog",
                   provenance={"path": report.relative_to(ROOT).as_posix(), "sha256": digest(report)}, device="cpu")


if __name__ == "__main__":
    main()
