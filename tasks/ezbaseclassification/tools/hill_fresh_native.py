"""Freeze independent native examples whose text supports a provisional catalog label."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
from pathlib import Path
import sys
from time import monotonic

from breadth_datasets import folding, order
from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import CaptionIndex, COMPATIBILITY, DESCRIPTION_FIELDS, FORMATS, TITLE_FIELDS
from golden_input_scope import complete_small_sources, pool_records
from hill_evaluate import verify_checkpoint
from hill_model import assert_inputs, bounded_stop
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current
from training_evidence_identity import training_evidence_key


def caption_anchor(index, evidence):
    segments = []
    whole_title = set()
    for chunk in evidence.split(" | "):
        field, _, value = chunk.partition(": ")
        name = field.casefold()
        if name not in TITLE_FIELDS | DESCRIPTION_FIELDS or not value:
            continue
        payload = COMPATIBILITY.split(value, maxsplit=1)[0]
        if name in TITLE_FIELDS:
            whole_title.add(tuple(folding(payload).split()))
        segments.append((name in TITLE_FIELDS, chunk))
    titles = [chunk for is_title, chunk in segments if is_title]
    details = [chunk for is_title, chunk in segments if not is_title]
    title = index.match(" | ".join(titles))
    if not title:
        return None
    description = index.match(" | ".join(details))
    if description and description[0] != title[0]:
        return None
    if any(index.lookup.get(words, (None,))[0] == title[0] for words in whole_title):
        return title[0], "whole title"
    if description and description[0] == title[0]:
        return title[0], "consistent title and description"
    return None


def balanced_families(candidates, seed, limit):
    tracks = defaultdict(list)
    for row in candidates.values():
        tracks[row["source"]].append(row)
    for source, rows in sorted(tracks.items()):
        rows.sort(key=lambda row: order(seed, row["id"]))
        tracks[source] = deque(rows)
    remaining = deque(sorted(tracks))
    families = set()
    while remaining and len(families) < limit:
        source = remaining.popleft()
        rows = tracks[source]
        while rows and rows[0]["group"] in families:
            rows.popleft()
        if rows:
            candidate = rows.popleft()
            families.add(candidate["group"])
            yield candidate
        if rows:
            remaining.append(source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=20)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(CATALOG)
    index = CaptionIndex(catalog)
    guard = read_json(ROOT / config["fit_guard"])
    previous = list(normalized_rows(config["previous_native"]))
    prior_families = {row["expected"].rpartition("/")[0] for row in previous if row["expected"]}
    prior_evidence = {training_evidence_key(row) for row in previous}
    exposed = set()
    for checkpoint in config["checkpoints"]:
        folder = verify_checkpoint(checkpoint)
        exposed.update(row.get("group") or row["family"] for row in read_json(folder / "training.json")["events"])
    allowed = set(guard["family_ids"]) - prior_families - exposed
    profiles = defaultdict(Counter)
    candidates = {}
    for stream in (pool_records(config, progress), complete_small_sources(config, progress)):
        for source, group, product in stream:
            if monotonic() >= stop:
                raise TimeoutError("The fingerprinted input scan did not finish")
            counts = profiles[source]
            counts["groups"] += 1
            if product["reason"] or not product["product_id"]:
                counts["invalid"] += 1
                continue
            evidence = product["evidence"]
            anchor = caption_anchor(index, evidence)
            if not anchor:
                continue
            leaf, reason = anchor
            family = leaf.rpartition("/")[0]
            counts["text_anchored"] += 1
            if family not in allowed or training_evidence_key({"evidence": evidence}) in prior_evidence:
                counts["prior_or_fit_scope"] += 1
                continue
            counts["independent_candidates"] += 1
            identity = sha256(f"{source}|{group}".encode()).hexdigest()
            row = {"id": f"native-anchor-{identity[:24]}", "source": source, "group": family, "expected": leaf,
                   "language": product["language"], "fixture_language": product["language"],
                   "format": FORMATS[progress["source_profile"][source]["format"]], "kind": "provisional_exact",
                   "evidence": evidence, "possible_leaves": [], "label_evidence": reason,
                   "source_group_sha256": identity, "evidence_sha256": sha256(evidence.encode()).hexdigest()}
            key = source, family
            if key not in candidates or order(config["seed"], row["id"]) < order(config["seed"], candidates[key]["id"]):
                candidates[key] = row
    rows = list(balanced_families(candidates, config["seed"], config["target_families"]))
    if (not rows and not config.get("allow_empty")) or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Missing or repeated native references")
    archive = persist(FOLDER / f"{config['id']}-evidence.jsonl.gz", rows)
    report = {"evidence": archive, "families": len(rows), "raw_scope_profiles": profiles,
              "eligible_prescan_families": len({row["group"] for row in candidates.values()}),
              "labels_by_evidence": Counter(row["label_evidence"] for row in rows),
              "source_counts": Counter(row["source"] for row in rows),
              "languages": Counter(row["language"] for row in rows),
              "formats": Counter(row["format"] for row in rows),
              "excluded_previous_native_families": len(prior_families),
              "checkpoint_families_excluded": len(exposed), "seconds": monotonic() - started}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, report)
    update_current(phase=f"Froze {len(rows):,} distinct native families with provisional text-supported labels",
                   breadth_datasets={"native reference groups": len(rows), "represented suppliers": len(report["source_counts"])},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
