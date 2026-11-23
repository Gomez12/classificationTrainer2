"""Measure exact-token candidate retrieval on the two frozen 25,000-record panels."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
from math import log
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import perf_counter

import numpy as np

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current

WIDTH = 8
POLICIES = ("leaf_tokens", "leaf_and_parent_tokens")


class ExactIndex:
    """Keep one row per leaf and language, with separate leaf and parent weights."""

    def __init__(self, catalog, terms):
        self.leaves = catalog.leaves
        self.languages = [locale.split("-")[0] for locale in catalog.languages]
        self.width = len(self.leaves)
        self.shape = (len(self.languages), self.width)
        postings = defaultdict(list)
        for position, path in enumerate(self.leaves):
            parent = path.rsplit("/", 1)[0]
            for tag, locale in enumerate(catalog.languages):
                title = list(dict.fromkeys(terms(catalog.nodes[path][locale])))
                context = set(terms(catalog.nodes[parent][locale])) - set(title)
                factor = 1.0 / (0.75 + 0.05 * len(title))
                index = self.width * tag + position
                for order, token in enumerate(title):
                    postings[token].append((index, factor * (1.22 if order == 0 else 1.0), 0.0))
                for token in context:
                    postings[token].append((index, 0.0, 0.28))
        self.index = {}
        for token, rows in postings.items():
            ids, leaf, context = zip(*rows)
            idf = min(4.5, log(1 + self.width / len({index % self.width for index in ids})))
            self.index[token] = (np.asarray(ids, dtype=np.int32),
                                 np.asarray(leaf, dtype=np.float32) * idf,
                                 np.asarray(context, dtype=np.float32) * idf)

    def rank(self, scores):
        positive = np.flatnonzero(scores > 0)
        if len(positive) > WIDTH:
            values = scores[positive]
            cutoff = np.partition(values, -WIDTH)[-WIDTH]
            higher = positive[values > cutoff]
            tied = positive[values == cutoff][:WIDTH - len(higher)]
            positive = np.concatenate((higher, tied))
        ranked = sorted(positive, key=lambda index: (-scores[index], index))
        return [self.leaves[index] for index in ranked]

    def retrieve(self, query, language):
        leaf = np.zeros(self.shape, dtype=np.float32)
        context = np.zeros_like(leaf)
        base = leaf.ravel()
        additional = context.ravel()
        for token in dict.fromkeys(query):
            if token in self.index:
                keys, prior, extra = self.index[token]
                base[keys] += prior
                additional[keys] += extra
        prefix = language.split("-")[0]
        if prefix in self.languages:
            language_index = self.languages.index(prefix)
            leaf[language_index] *= 1.1
            context[language_index] *= 1.1
        return self.rank(leaf.max(axis=0)), self.rank((leaf + context).max(axis=0))


def measure(counts, menu, expected):
    counts["records"] += 1
    counts["with_candidates"] += bool(menu)
    counts["full_menu"] += len(menu) == WIDTH
    if expected is None:
        return
    parent = expected.rsplit("/", 1)[0]
    counts["eligible"] += 1
    counts["exact_at_1"] += bool(menu and menu[0] == expected)
    counts["exact_at_8"] += expected in menu
    counts["family_at_8"] += any(path.rsplit("/", 1)[0] == parent for path in menu)


def panel_rows(manifest):
    path = (ROOT / manifest["path"]).resolve()
    if not path.is_relative_to(FOLDER) or digest(path) != manifest["sha256"]:
        raise ValueError("The frozen development panel differs from its fingerprint")
    content = sha256()
    with gzip.open(path, "rb") as archive:
        for line in archive:
            content.update(line)
            yield json.loads(line)
    if content.hexdigest() != manifest["payload_sha256"]:
        raise ValueError("The panel payload differs from its fingerprint")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    progress = read_json(PROGRESS)
    deadline = datetime.fromisoformat(progress["deadline"])
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Input has changed: {path}")
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.retrieval import evidence_terms, terms
    catalog = Catalog(CATALOG)
    valid_leaves = set(catalog.leaves)
    update_current(phase="Indexing catalog labels for the matched 25,000-record candidate comparisons")
    index = ExactIndex(catalog, terms)
    reports = {}
    traces = {}
    started = perf_counter()
    for name, path in config["panels"].items():
        manifest = read_json(ROOT / path)
        synthetic = name == "catalog_synthetic"
        tally = defaultdict(Counter)
        language_scores = defaultdict(lambda: defaultdict(Counter))
        crossed = Counter()
        groups = set()
        paired = defaultdict(lambda: [0, 0, 0])
        trace = FOLDER / f"scale-retrieval-{name}.jsonl.gz"
        seconds = perf_counter()
        completed = 0
        with trace.open("xb") as output, gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as stream:
            for row in panel_rows(manifest):
                if completed % 128 == 0 and (deadline - datetime.now(timezone.utc)).total_seconds() < 10:
                    break
                expected = row["expected"] if synthetic else None
                if synthetic and expected not in valid_leaves:
                    raise ValueError("The registered synthetic target is absent from the catalog")
                article = row if synthetic else row["article"]
                group = row["group"] if synthetic else row["group_key"]
                menus = index.retrieve(evidence_terms(article["evidence"]), article["language"])
                for policy, menu in zip(POLICIES, menus, strict=True):
                    measure(tally[policy], menu, expected)
                    measure(language_scores[article["language"]][policy], menu, expected)
                groups.add(group)
                if expected:
                    hits = [expected in menu for menu in menus]
                    paired[group][0] += 1
                    paired[group][1] += hits[0]
                    paired[group][2] += hits[1]
                    crossed["gained_at_8"] += hits[1] and not hits[0]
                    crossed["lost_at_8"] += hits[0] and not hits[1]
                stream.write((json.dumps({"key": row["id"] if synthetic else group, "expected": expected,
                                          "leaf_tokens": menus[0], "leaf_and_parent_tokens": menus[1]}) + "\n").encode())
                completed += 1
                if completed % 2500 == 0:
                    update_current(phase=f"{name} candidate comparison measured {completed:,} matched records")
        group_rates = ({policy: sum(values[arm] / values[0] for values in paired.values()) / len(paired)
                        for arm, policy in enumerate(POLICIES, 1)} if paired else {})
        reports[name] = {
            "records": completed, "planned": manifest["records"], "groups": len(groups),
            "seconds": perf_counter() - seconds, "policies": tally, "languages": language_scores,
            "paired_changes": crossed, "group_weighted_exact_at_8": group_rates,
            "verified_classification_targets": completed if synthetic else 0,
        }
        traces[name] = {"path": trace.relative_to(ROOT).as_posix(), "sha256": digest(trace)}
        update_current(retrieval_scale=reports, phase=f"Saved {completed:,} matched candidate comparisons for {name}")
    result = {"scope": "candidate_retrieval_only", "panels": reports, "traces": traces,
              "native_labels_verified": 0, "model_predictions": 0,
              "execution_seconds": perf_counter() - started, "peak_process_rss_bytes": getrusage(RUSAGE_SELF).ru_maxrss}
    write_json(FOLDER / "scale-retrieval-result.json", result)
    update_current(retrieval_scale=reports, diagnostics=traces,
                   phase="Matched retrieval results saved for Teacher review", device="cpu")


if __name__ == "__main__":
    main()
