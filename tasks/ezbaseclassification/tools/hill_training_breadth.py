"""Stage a bounded, provenance-preserving training bank across official leaves."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current


def training_bank(rows, blocked_families, blocked_leaves, allowed, seed, views_per_leaf, stop):
    positive, controls = defaultdict(dict), defaultdict(dict)
    counts = Counter()
    families, leaves = set(), set()
    for row in rows:
        if counts["source_records"] % 100_000 == 0 and monotonic() >= stop:
            raise TimeoutError("The guarded source scan exceeded the training preparation bound")
        family, leaf = row["group"], row["expected"]
        paths = [leaf] if leaf else row["possible_leaves"]
        if (family in blocked_families or not row["cues_preserved"] or len(set(paths)) != (1 if leaf else 2)
                or any(p not in allowed or p in blocked_leaves or p.rpartition("/")[0] != family for p in paths)):
            raise ValueError(f"Invalid or excluded training record {row['id']}")
        counts["source_records"] += 1
        families.add(family)
        key = row["format"], row["fixture_language"]
        priority = sha256(f"{seed}|{row['id']}".encode()).digest()
        if leaf:
            leaves.add(leaf)
            choices = positive[leaf]
            counts["source_exact"] += 1
        else:
            choices = controls[family]
            counts["source_controls"] += 1
        if key not in choices or priority < choices[key][0]:
            choices[key] = (priority, row)

    result = []
    for pool, take in ((positive, views_per_leaf), (controls, 2)):
        for identity in sorted(pool):
            shortlist = sorted(pool[identity].values(), key=lambda item: item[0])
            result.extend(row for _, row in shortlist[:take])
    if len({row["id"] for row in result}) != len(result):
        raise ValueError("Repeated source identities in the training bank")
    return result, {**counts, "source_families": len(families), "source_leaves": len(leaves)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=25)
    source = read_json(ROOT / config["source_manifest"])
    guard = read_json(ROOT / source["fit_guard"])
    if source["split"] != "train" or not source.get("training_eligible") or source["catalog_sha256"] != digest(CATALOG):
        raise ValueError("The source manifest does not authorize this training catalog and split")
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    update_current(phase="Auditing every training record and selecting alternate export shapes", device="cpu")
    bank, counts = training_bank(normalized_rows(source), set(guard["family_ids"]), set(guard["blocked_leaves"]),
                                 set(Catalog(CATALOG).leaves), config["seed"], config["views_per_leaf"], stop)
    if (counts["source_records"], counts["source_families"], counts["source_leaves"]) != (
        source["records"], source["families"], source["leaves"]
    ):
        raise ValueError("The scanned training breadth differs from the verified source manifest")
    positive = [row for row in bank if row["expected"]]
    controls = len(bank) - len(positive)
    families = len({row["group"] for row in positive})
    leaves = len({row["expected"] for row in positive})
    if leaves != source["leaves"]:
        raise ValueError("Training-bank selection lost a permitted leaf")
    archive = persist(FOLDER / f"{config['id']}-training.jsonl.gz", bank)
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"dataset": archive, "source": counts, "exact": len(positive),
                        "controls": controls, "positive_families": families, "positive_leaves": leaves,
                        "formats": Counter(row["format"] for row in bank),
                        "languages": Counter(row["fixture_language"] for row in bank),
                        "sources": Counter(row.get("source", "Earlier source-shaped curriculum") for row in bank),
                        "seconds": monotonic() - started})
    update_current(phase=f"Staged {len(bank):,} admissible training products spanning {leaves:,} distinct leaves",
                   breadth_datasets={"records scanned": counts["source_records"], "staged training records": len(bank),
                                     "staged families": families, "staged exact categories": leaves, "review controls": controls},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
