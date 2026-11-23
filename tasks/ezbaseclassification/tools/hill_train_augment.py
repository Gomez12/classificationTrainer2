"""Generate a broad long-evidence supplement from the training split."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import chain, islice
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from breadth_ingestion import verified_rows, write_fixture
from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_input_evidence import cues, installed_reader, stress_case
from hill_model import assert_inputs, bounded_stop
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, SOURCE_TASK, TASK, update_current


def family_draw(rows, count, seed, prohibited):
    shaped = defaultdict(list)
    for row in rows:
        if row["group"] in prohibited:
            raise ValueError("A protected evaluation family is present in the training source")
        priority = sha256(f"{seed}|{row['id']}".encode()).digest()
        mode = int.from_bytes(priority[:4]) % 3
        shaped[row["group"]].append((priority, mode, row))
    families = sorted(shaped, key=lambda group: sha256(f"{seed}|{group}".encode()).digest())
    for group in families:
        shaped[group].sort(key=lambda item: item[0], reverse=True)
    seen = set()
    produced = 0
    while families and produced < count:
        following = []
        for group in families:
            available = shaped[group]
            while available:
                _, mode, row = available.pop()
                signature = (row["expected"], row["group"], row["language"], row["format"],
                             tuple(row.get("possible_leaves", [])), mode)
                if signature not in seen:
                    seen.add(signature)
                    produced += 1
                    yield mode, row
                    break
            if available:
                following.append(group)
            if produced == count:
                return
        families = following


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    entry = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(entry, config, progress, reserve=45)
    sys.path.insert(0, str(RELEASE))
    sys.path.append(str(SOURCE_TASK / "tools"))
    from runtime.catalog import Catalog
    from runtime.supplier_input import iter_file_products

    catalog = Catalog(CATALOG)
    generated = read_json(ROOT / config["source_manifest"])
    blocked = set()
    for path in config["protected"]:
        data = read_json(ROOT / path)
        blocked.update(data["family_ids"] if "family_ids" in data else data["reserved_families"])
    target = config["target"]
    examples = family_draw(verified_rows(generated), target, config["seed"], blocked)
    measures, formats, languages = Counter(), Counter(), Counter()
    groups, leaves = set(), set()
    basename = "source-shaped-long-evidence-curriculum-v1"

    def parsed_rows():
        while monotonic() < stop and (sample := list(islice(examples, 800))):
            batches = defaultdict(list)
            for mode, original in sample:
                row = stress_case(catalog, original, mode)
                row["id"] = f"{basename}-{measures['generated']+1:06}"
                batches[row["format"], row["language"]].append(row)
                measures["generated"] += 1
            with TemporaryDirectory(dir=FOLDER, prefix="train-evidence-") as workspace:
                directory = Path(workspace)
                for (format_name, locale), part in batches.items():
                    path = write_fixture(part, directory, format_name, locale)
                    expected = {row["id"]: row for row in part}
                    found = set()
                    with installed_reader(True):
                        outcomes = list(iter_file_products(path, path.suffix.lower()))
                    for result in outcomes:
                        row = expected.get(result.product_id)
                        if row is None or result.product_id in found:
                            measures["unexpected_identity"] += 1
                            continue
                        found.add(result.product_id)
                        if not cues(catalog, row, result):
                            measures["cue_loss"] += 1
                            continue
                        measures["retained"] += 1
                        measures["review_control"] += not bool(row["expected"])
                        if row["expected"]:
                            leaves.add(row["expected"])
                        groups.add(row["group"])
                        formats[format_name] += 1
                        languages[locale] += 1
                        yield {**{key: row[key] for key in ("id", "group", "expected", "format", "kind", "layout")},
                               "language": result.language, "fixture_language": locale, "evidence": result.evidence,
                               "cues_preserved": True, "possible_leaves": row.get("possible_leaves", []),
                               "training_variant": row["stress_mode"]}
                    measures["missing_identifiers"] += len(expected.keys() - found)
            if measures["generated"] % 8000 == 0:
                update_current(phase=f"Generated and read {measures['retained']:,} training-only supplier variants",
                               breadth_datasets={"long evidence training records": measures["retained"],
                                                 "long evidence training families": len(groups)})

    supplement = persist(FOLDER / f"{basename}.jsonl.gz", parsed_rows())
    if measures["retained"] != target or groups != set(generated["family_ids"]):
        raise ValueError("Long-evidence expansion did not reach the registered size and independent family coverage")
    if any(measures[key] for key in ("missing_identifiers", "unexpected_identity", "cue_loss")):
        raise ValueError("The expanded training pool contains a parser or evidence regression")
    original = config["original_normalized"]
    combined = persist(FOLDER / f"{basename}-combined.jsonl.gz",
                       chain(normalized_rows(original), normalized_rows(supplement)))
    if combined["records"] != original["records"] + supplement["records"]:
        raise ValueError("Merged curriculum record count differs from the two verified sources")

    path = TASK / "datasets/syntheticdata" / f"{basename}.manifest.json"
    report = {"id": basename, "version": "1", "split": "train", **combined, "supplement": supplement,
              "parent_normalized": original, "original_source": config["source_manifest"],
              "protected_manifests": config["protected"], "families": len(groups), "family_ids": sorted(groups),
              "supplement_labeled_leaves": len(leaves), "branches": len({group.partition("/")[0] for group in groups}),
              "formats": formats, "languages": languages, "measurements": measures, "target": target,
              "seconds": monotonic() - entry, "seed": config["seed"], "configuration": config["id"]}
    write_json(path, report)
    write_json(FOLDER / f"{config['id']}.json", report)
    update_current(phase="Saved merged training corpus and verified labels across all training families",
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)},
                   breadth_datasets={"new training records": supplement["records"],
                                     "merged training records": combined["records"], "covered families": len(groups)},
                   device="cpu")


if __name__ == "__main__":
    main()
