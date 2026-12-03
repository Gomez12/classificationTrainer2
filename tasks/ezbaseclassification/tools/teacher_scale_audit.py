"""Audit every synthetic record, eligibility partition, evidence identity and shard."""

import argparse
from collections import Counter
import gzip
import json
from unicodedata import normalize
from pathlib import Path
from time import perf_counter

from breadth_datasets import WORDS, folding
from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_context_prior import verify
from teacher_wide_numeric import Catalog
from training_evidence_identity import training_evidence_key


def caption(value):
    """Preserve meaningful technical punctuation such as SKG safety ratings."""
    return " ".join(normalize("NFKC", value).casefold().split())


def audit(config):
    verify(config)
    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    plan = read_json(ROOT / config["split_plan"])
    manifest = read_json(ROOT / config["manifest"])
    if not manifest["complete"] or manifest["catalog"] != catalog.version:
        raise ValueError("Incomplete or mismatched curriculum")
    training = set(plan["training_families"])
    protected = set(plan["protected_families"]) | set(plan["fresh_evaluation_pool"])
    blocked = set(plan["blocked_leaves"])
    if training & protected:
        raise ValueError("Training and evaluation overlap")
    labels = {(path, locale): caption(name) for path in catalog.leaves
              for locale, name in catalog.nodes[path].items()}
    distinct = set()
    families, leaves = set(), set()
    counts, languages, layouts, branches, errors = (Counter() for _ in range(5))
    examples = {}
    punctuation = Counter()
    for shard in manifest["shards"]:
        path = ROOT / shard["path"]
        if digest(path) != shard["sha256"]:
            raise ValueError(f"Shard bytes changed: {path}")
        before = counts.copy()
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                counts["records"] += 1
                family, locale = row["family"], row["language"]
                expected = row["expected"]
                options = [expected] if expected else row["possible_leaves"]
                normalized = caption(row["evidence"])
                key = training_evidence_key(row)
                if key in distinct:
                    raise ValueError(f"Duplicate normalized evidence: {row['id']}")
                distinct.add(key)
                if row["split"] != "train" or not row["id"].endswith(f"-{counts['records']:07d}"):
                    raise ValueError("Invalid partition or record order")
                if family not in training or family in protected:
                    raise ValueError("Protected family in a training shard")
                if (len(set(options)) != (1 if expected else 2) or row["source_leaf"] not in options
                        or any(path in blocked or path.rsplit("/", 1)[0] != family or not labels.get((path, locale))
                               for path in options)):
                    raise ValueError(f"Invalid recorded path: {row['id']}")
                if any(labels[path, locale] not in normalized for path in options):
                    raise ValueError(f"Required catalog evidence is absent: {row['id']}")
                # An explicitly excluded sibling cannot break the positive label.
                excluded = WORDS[locale][8] + ": "
                references = [caption(field[len(excluded):]) for field in row["evidence"].split(" | ")
                              if field.startswith(excluded)]
                if expected and labels[expected, locale] in references:
                    errors["self_exclusion"] += 1
                    examples.setdefault("self_exclusion", row["id"])
                if not expected and len({labels[path, locale] for path in options}) != 2:
                    errors["indistinct_options"] += 1
                    examples.setdefault("indistinct_options", row["id"])
                if expected:
                    for reference in references:
                        if reference != labels[expected, locale] and folding(reference) == folding(labels[expected, locale]):
                            punctuation[locale, labels[expected, locale], reference] += 1
                else:
                    left, right = (labels[path, locale] for path in options)
                    if left != right and folding(left) == folding(right):
                        punctuation[locale, left, right] += 1
                counts["exact" if expected else "review"] += 1
                if expected:
                    leaves.add(expected)
                families.add(family)
                languages[locale] += 1
                layouts[row["format"]] += 1
                branches[family.split("/")[0]] += 1
        if counts["records"] - before["records"] != shard["records"] or counts["exact"] - before["exact"] != shard["exact"]:
            raise ValueError("Shard counts differ from the manifest")
    if (counts["records"], counts["exact"], counts["review"], len(distinct), len(families), len(leaves)) != (
            manifest["records"], manifest["exact"], manifest["review_controls"],
            manifest["records"], manifest["families"], manifest["leaves"]):
        raise ValueError("Archive inventory differs from the manifest")
    if layouts != manifest["source_layouts"] or languages != manifest["languages"] or branches != manifest["branches"]:
        raise ValueError("Archive distributions differ from the manifest")
    write_json(ROOT / config["output"], {
        "verified": not errors, "counts": counts, "errors": errors, "examples": examples,
        "families": len(families), "leaves": len(leaves), "shards": len(manifest["shards"]),
        "language_counts": languages, "source_layout_counts": layouts, "branch_counts": branches,
        "symbol_distinctions": [{"language": item[0], "label": item[1], "other": item[2], "count": quantity}
                                for item, quantity in sorted(punctuation.items())],
        "protected_overlap": 0, "duplicate_evidence": 0, "seconds": perf_counter()-started,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    audit(read_json(parser.parse_args().config))


if __name__ == "__main__":
    main()
