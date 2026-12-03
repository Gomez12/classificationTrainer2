"""Choose a balanced family-first numeric fit sample from the complete archive."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter

from breadth_datasets import WORDS, folding
from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.retrieval import ProductSearch
from teacher_context_prior import verify
from teacher_wide_breadth_dataset import balanced
from teacher_wide_numeric import Catalog, WIDTH


def random_order(seed, value):
    return sha256(f"{seed}|{value}".encode()).digest()


def sample(manifest, order, config):
    seeds = config["seed"]
    rank = {family: index for index, family in enumerate(order)}
    desired_reviews = set(order[:config["review_families"]])
    positive, alternatives, review = {}, {}, {}
    records = 0
    for shard in manifest["shards"]:
        path = ROOT / shard["path"]
        if digest(path) != shard["sha256"]:
            raise ValueError("Input archive changed after the full audit")
        with gzip.open(path, "rt", encoding="utf-8") as archived:
            for line in archived:
                row = json.loads(line)
                records += 1
                group = row["family"]
                code = random_order(seeds, row["id"])
                if row["expected"]:
                    preferred = "excluded_reference" if rank[group] % 5 < 2 else "sold_item"
                    key = (row["kind"] != preferred, code)
                    if group not in positive or key < positive[group][0]:
                        if group in positive:
                            alternatives[group] = positive[group]
                        positive[group] = key, row
                    elif group not in alternatives or key < alternatives[group][0]:
                        alternatives[group] = key, row
                elif group not in review or code < review[group][0]:
                    review[group] = code, row
    if records != manifest["records"] or set(positive) != set(order):
        raise ValueError("The fit sample did not see all audited exact records")
    desired_reviews |= set(family for family in order if rank[family] % 9 == 2)
    first = []
    for index, family in enumerate(order):
        first.append(positive[family][1])
        if index % 6 == 2 and family in desired_reviews and family in review:
            first.append(review[family][1])
    present = {row["family"] for row in first if not row["expected"]}
    remainder = [review[f][1] for f in order if f in review and f not in present]
    first.extend(remainder[:max(0, config["review_families"] - len(present))])
    extra = []
    for family in order:
        if family in alternatives:
            extra.append(alternatives[family][1])
        if len(extra) == config["extra_families"]:
            break
    return first + extra, records


def menus(catalog, selected, plan, seed):
    training = set(plan["training_families"])
    blocked = set(plan["blocked_leaves"])
    universe = sorted(path for path in catalog.leaves if path.rsplit("/", 1)[0] in training and path not in blocked)
    eligible = set(universe)
    lexicon = ProductSearch(catalog)
    signatures = Counter((locale, folding(label)) for path in catalog.leaves
                         for locale, label in catalog.nodes[path].items())
    families = defaultdict(list)
    for path in universe:
        families[path.rsplit("/", 1)[0]].append(path)
    result = []
    for index, row in enumerate(selected):
        evidence = row["evidence"]
        expected, locale, group = (row[key] for key in ("expected", "language", "family"))
        rng = Random(f"{seed}|{row['id']}")
        # Preserve official context for repeated titles, but show the model some
        # unique sold captions without the synthetic ancestor field.
        if expected and index % 2 and signatures[locale, folding(catalog.nodes[expected][locale])] == 1:
            prefix = f"{WORDS[locale][2]}: "
            evidence = " | ".join(piece for piece in evidence.split(" | ") if not piece.startswith(prefix))
        semantic = [path for path, _ in lexicon.retrieve(evidence, 520, locale) if path in eligible]
        siblings = list(families[group])
        rng.shuffle(siblings)
        anchored = [expected] if expected else row["possible_leaves"]
        nearby = list(dict.fromkeys([*semantic[:36], *siblings[:12], *semantic[36:]]))
        neighbors = [item for item in nearby if item not in anchored]
        # Mix hard negatives with other categories and retain the incumbent
        # broad candidate-position distribution.
        hard = neighbors[:124]
        reserved = set(hard).union(anchored)
        filler = rng.sample([item for item in universe if item not in reserved],
                            WIDTH-len(anchored)-len(hard))
        paths = hard+filler
        for item in anchored:
            lower, upper = rng.choices([(0, 12), (12, 48), (48, 100), (100, len(paths)+1)],
                                       weights=(50, 30, 12, 8))[0]
            paths.insert(rng.randrange(lower, upper), item)
        if len(paths) != WIDTH or len(set(paths)) != WIDTH or not set(paths) <= eligible:
            raise ValueError("The training candidate menu violates the family split")
        result.append({**row, "evidence":evidence, "paths":paths,
                       "target":paths.index(expected)+1 if expected else 0})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    verify(config)
    started = perf_counter()
    manifest = read_json(ROOT / config["manifest"])
    audit = read_json(ROOT / config["audit"])
    if not audit["verified"] or audit["counts"]["records"] != manifest["records"]:
        raise ValueError("Expected an independently verified complete archive")
    plan = read_json(ROOT / config["split_plan"])
    catalog = Catalog(ROOT / config["catalog"])
    order = list(balanced(manifest["family_ids"], config["seed"]))
    selected, records = sample(manifest, order, config)
    result = menus(catalog, selected, plan, config["seed"])
    if len({row["id"] for row in result}) != len(result):
        raise ValueError("Fit sample repeats a product identifier")
    target = ROOT / config["output"]
    write_json(target, result)
    write_json(target.with_name("results.json"), {
        "archive_rows_read": records, "selected": len(result),
        "exact": sum(bool(row["expected"]) for row in result),
        "review": sum(not row["expected"] for row in result),
        "families": len(set(order)),
        "branches": len({group.split("/")[0] for group in order}),
        "languages": Counter(row["language"] for row in result),
        "source_layouts": Counter(row["format"] for row in result),
        "evidence_kinds": Counter(row["kind"] for row in result),
        "training_records_sha256": digest(target),
        "seconds": perf_counter()-started,
    })


if __name__ == "__main__":
    main()
