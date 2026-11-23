"""Select verified training families with difficult local catalog choices."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import heapq
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint
from hill_fit import candidate_builder
from hill_model import assert_inputs, bounded_stop
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current


def sample_rows(source, blocked, aliases, exposed, seed, width):
    sample = defaultdict(list)
    counts = Counter()
    for row in source:
        counts["scanned"] += 1
        expected = row["expected"]
        labels = (expected,) if expected else row["possible_leaves"]
        if row["group"] in blocked or not labels or any(leaf in aliases for leaf in labels):
            raise ValueError("Training sample encountered a protected label or family")
        if row["group"] in exposed:
            counts["previously_exposed"] += 1
            continue
        role = bool(expected)
        priority = int.from_bytes(sha256(f"{seed}|{row['id']}".encode()).digest()[:8], "big")
        heap = sample[row["group"], role]
        record = (-priority, row["id"], row)
        if len(heap) < (width if role else 1):
            heapq.heappush(heap, record)
        elif record[:2] > heap[0][:2]:
            heapq.heapreplace(heap, record)
    return sample, counts


def sibling_similarity(catalog, terms):
    families = defaultdict(list)
    for leaf in catalog.leaves:
        families[leaf.rpartition("/")[0]].append(leaf)

    @lru_cache(maxsize=None)
    def measure(leaf, locale):
        labels = catalog.nodes[leaf]
        tag = locale if locale in labels else "nl-NL"
        wanted = set(terms(labels[tag]))
        best = 0.0
        for sibling in families[leaf.rpartition("/")[0]]:
            if sibling == leaf:
                continue
            other = set(terms(catalog.nodes[sibling][tag]))
            if wanted | other:
                best = max(best, len(wanted & other) / len(wanted | other))
        return best

    return measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=25)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import evidence_terms

    catalog = Catalog(CATALOG)
    guard = read_json(ROOT / config["guard"])
    blocked, aliases = set(guard["family_ids"]), set(guard["blocked_leaves"])
    reference = verify_checkpoint(config["initial_adapter"])
    exposed = {row["group"] for row in read_json(reference / "training.json")["events"]}
    candidate_source, counts = sample_rows(normalized_rows(config["training"]), blocked, aliases, exposed,
                                          config["seed"], config["variants_per_family"])
    if counts["scanned"] != config["training"]["records"]:
        raise ValueError("Did not read the complete registered training corpus")
    matches = sibling_similarity(catalog, terms)
    shortlist = candidate_builder("fused_eight", catalog, WeightedIndex(catalog, terms), terms, evidence_terms)
    selected = []
    reasons = Counter()
    eligible_groups = sorted({key[0] for key in candidate_source})
    for family in eligible_groups:
        if monotonic() >= stop:
            raise TimeoutError("Unable to inspect every admissible sampled training family")
        rated = []
        for _, _, row in sorted(candidate_source.get((family, True), ())):
            expected = row["expected"]
            menu = shortlist(row)
            position = menu.index(expected) + 1 if expected in menu else 9
            sibling = matches(expected, row["fixture_language"])
            counts[f"rank_{position}"] += 1
            if position > 1 or sibling >= config["sibling_similarity"]:
                rated.append((position, sibling, row["id"], row))
        if rated:
            position, similarity, _, winner = max(rated)
            reason = "not ranked first" if position > 1 else "similar catalog sibling"
            selected.append({**winner, "difficulty": reason, "fused_rank": position,
                             "sibling_similarity": similarity})
            reasons[reason] += 1
            if review := candidate_source.get((family, False)):
                selected.append({**review[0][2], "difficulty": "inherent review"})
                reasons["inherent review"] += 1
    archive = persist(FOLDER / f"{config['id']}-training.jsonl.gz", selected)
    families = {row["group"] for row in selected if row["expected"]}
    report = {"training": archive, "families": len(families), "sampled_families": len(eligible_groups),
              "reasons": reasons, "counts": counts, "formats": Counter(row["format"] for row in selected),
              "seconds": monotonic() - started}
    if not families:
        raise ValueError("The bounded family sample supplied no difficult exact labels")
    output = FOLDER / f"{config['id']}.json"
    write_json(output, report)
    update_current(phase=f"Selected difficult verified training choices across {len(families)} new families",
                   breadth_datasets={"source rows verified": counts["scanned"], "difficult exact families": len(families)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
