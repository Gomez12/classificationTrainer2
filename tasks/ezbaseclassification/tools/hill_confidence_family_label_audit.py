"""Check that a named family disambiguates the whole hierarchy of a shared caption."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

from baseline import summarize
from breadth_datasets import folding
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference, terms
from teacher import FOLDER, update_current


def label_index(catalog):
    index = defaultdict(list)
    for leaf in catalog.leaves:
        for locale, label in catalog.nodes[leaf].items():
            index[locale, tuple(sorted(terms(label)))].append(leaf)
    return index


def conflicts(row, raw, catalog, index):
    target = row["expected"]
    if not target:
        return []
    locale = row["fixture_language"]
    caption = catalog.nodes[target][locale]
    if folding(caption) != folding(raw["input"]["name"]):
        raise ValueError("The authored title differs from its declared catalog caption")
    name = folding(catalog.labels(target, locale)[2])
    if name not in folding(raw["input"]["description"]) or name not in folding(row["evidence"]):
        raise ValueError("The named family cue is absent after ingestion")
    signature = locale, tuple(sorted(terms(caption)))
    return [path for path in index[signature] if path != target and
            any(folding(label) == name for label in catalog.labels(path, locale)[:3])]


def audit(split, entry, config, catalog, index):
    supplied = {row["id"]: row for row in rows(entry["inputs"])}
    kept, rejected = [], []
    for row in rows(entry["panel"]):
        if rivals := conflicts(row, supplied[row["id"]], catalog, index):
            rejected.append({
                "id": row["id"], "expected": row["expected"], "competing": sorted(rivals),
                "locale": row["fixture_language"], "source_family": catalog.labels(
                    row["expected"], row["fixture_language"])[2],
            })
        else:
            kept.append(row)
    verified = persist(FOLDER / f"{config['id']}-{split}.jsonl.gz", kept)
    results = {
        "panel": verified, "original_panel": entry["panel"], "excluded_ambiguous_references": rejected,
        "source_families": len({group for row in kept for group in (row["group"], row["contrast_group"])}),
        "expected_exact": sum(bool(row["expected"]) for row in kept),
        "formats": Counter(row["format"] for row in kept),
        "languages": Counter(row["fixture_language"] for row in kept),
        "calibration_training_eligible": entry["calibration_training_eligible"],
        "classifier_training_eligible": False,
    }
    if receipt := config["scored"].get(split):
        original = read_json(ROOT / receipt)
        if original["panel"] != entry["panel"]:
            raise ValueError("The stored decisions belong to a different split")
        accepted = {row["id"]: row for row in rows(original["accepted"])}
        matched = [accepted[row["id"]] for row in kept]
        report = {
            **original, "panel": verified, "original_score_receipt": receipt,
            "accepted": persist(FOLDER / f"{config['id']}-{split}-retained-scores.jsonl.gz", matched),
            "decision_metrics": summarize(matched), "new_model_forwards": 0,
        }
        path = FOLDER / f"{config['id']}-{split}-retained-scores.json"
        write_json(path, report)
        results["scored_subset"] = {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    _, _, catalog, _, _, _ = load_reference("cpu")
    panels = read_json(ROOT / config["panels"])["panels"]
    lookup = label_index(catalog)
    audited = {split: audit(split, entry, config, catalog, lookup) for split, entry in panels.items()}
    output = FOLDER / f"{config['id']}.json"
    report = {"catalog": catalog.version, "panels": audited, "new_model_forwards": 0,
              "seconds": monotonic() - started}
    write_json(output, report)
    update_current(phase="Verified shared-caption references across all catalog ancestor levels",
                   hill_metrics={split: len(entry["excluded_ambiguous_references"])
                                 for split, entry in audited.items()},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
