"""Test source-field-weighted candidate retrieval on the full shaped development panels."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from breadth_datasets import WORDS, folding
from framework.methodology.state import ROOT, digest, read_json, write_json
from retrieval_scale_trial import ExactIndex, measure
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current

CONTEXT = {
    "brand", "merk", "marke", "marque", "specification", "specificationheader", "specificationfooter",
    "kind", "type", "range", "group", "gamme", "groep", "produktreihe", "application",
    "toepassing", "verwendung",
}
ITEM_PREFIXES = {folding(words[0]) for words in WORDS.values()}
REFERENCES = {folding(words[8]) for words in WORDS.values()}
TITLES = {"name", "naam", "articlename", "article name", "productname", "productnaam", "title"}
DETAILS = {"description", "omschrijving", "beschreibung", "description1", "désignation"}
METHODS = ("exact_tokens", "sale_field_weights", "first_four_preserved")


def query_weights(text, tokenize):
    result = {}
    for chunk in text.split(" | "):
        field, separator, value = chunk.partition(": ")
        field_key = folding(field) if separator else ""
        label, divider, body = value.partition(": ")
        qualifier = folding(label) if divider else ""
        if field_key in REFERENCES or qualifier in REFERENCES:
            continue
        if field_key in ITEM_PREFIXES or qualifier in ITEM_PREFIXES:
            weight = 2.25
            payload = body if qualifier in ITEM_PREFIXES else value
        elif field_key in TITLES:
            weight, payload = 1.35, value
        elif field_key in DETAILS:
            weight, payload = 1.2, value
        elif field_key in CONTEXT or field_key.startswith("specification "):
            weight, payload = 0.55, value
        else:
            weight, payload = 1.0, value if separator else chunk
        for token in tokenize(payload):
            result[token] = max(weight, result.get(token, 0.0))
    return result


class WeightedIndex(ExactIndex):
    def weighted(self, query, language):
        scores = np.zeros(self.shape, dtype=np.float32)
        flat = scores.ravel()
        for token, weight in query.items():
            if token in self.index:
                positions, title, parent = self.index[token]
                flat[positions] += (title + parent) * weight
        locale = language.split("-")[0]
        if locale in self.languages:
            scores[self.languages.index(locale)] *= 1.1
        return self.rank(scores.max(axis=0))


def normalized_rows(descriptor):
    path = (ROOT / descriptor["path"]).resolve()
    if not path.is_relative_to(ROOT / ".artifacts/ezbaseclassification") or digest(path) != descriptor["sha256"]:
        raise ValueError("A frozen breadth record archive changed")
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    progress = read_json(PROGRESS)
    deadline = datetime.fromisoformat(progress["deadline"])
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Frozen retrieval experiment input changed: {path}")
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import evidence_terms

    catalog = Catalog(CATALOG)
    index = WeightedIndex(catalog, terms)
    results = {}
    traces = {}
    changed = []
    started = perf_counter()
    for panel, reference in config["panels"].items():
        summary = defaultdict(Counter)
        by_form = defaultdict(lambda: defaultdict(Counter))
        group_success = defaultdict(lambda: [0] * 4)
        outcomes = defaultdict(Counter)
        path = FOLDER / f"hill-retrieval-{panel}.jsonl.gz"
        panel_start = perf_counter()
        records = 0
        groups = set()
        with path.open("xb") as output, gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0, compresslevel=2) as stream:
            for row in normalized_rows(reference):
                if records % 128 == 0 and (deadline - datetime.now(timezone.utc)).total_seconds() < 15:
                    break
                if panel == "golden_development":
                    article, truth, form, group, key = row, row["expected"], row["format"], row["group"], row["id"]
                    potential = set(row["possible_leaves"])
                else:
                    article, truth, form, group, key = row["article"], None, row["source_file"], row["group_key"], row["group_key"]
                    potential = set()
                text = article["evidence"]
                language = article["language"]
                _, base = index.retrieve(evidence_terms(text), language)
                weighted = index.weighted(query_weights(text, terms), language)
                protected = list(dict.fromkeys(base[:4] + weighted + base))[:8]
                choices = dict(zip(METHODS, (base, weighted, protected), strict=True))
                for number, (method, candidates) in enumerate(choices.items(), 1):
                    for counts in (summary[method], by_form[form][method]):
                        measure(counts, candidates, truth)
                        if potential:
                            counts["review_controls"] += 1
                            counts["both_ambiguous_leaves"] += potential.issubset(candidates)
                    if truth:
                        group_success[group][number] += truth in candidates
                        outcomes[method]["new_exact"] += truth not in base and truth in candidates
                        outcomes[method]["lost_exact"] += truth in base and truth not in candidates
                    outcomes[method]["menu_changed"] += candidates != base
                if truth:
                    group_success[group][0] += 1
                    if len(changed) < 24 and (truth in base) != (truth in weighted):
                        changed.append({"id": key, "format": form, "expected": truth, "menus": choices,
                                        "kind": row.get("kind")})
                groups.add(group)
                stream.write((json.dumps({"id": key, "expected": truth, "menus": choices,
                                          "group": group, "format_or_source": form}) + "\n").encode())
                records += 1
                if records % 5000 == 0:
                    update_current(phase=f"Compared product-field retrieval on {records:,} {panel} records")
        weighted_exact = ({method: sum(n[index] / n[0] for n in group_success.values()) / len(group_success)
                           for index, method in enumerate(METHODS, 1)} if group_success else {})
        results[panel] = {"records": records, "groups": len(groups), "target": reference["records"], "summary": summary,
                          "by_format_or_source": by_form, "outcomes": outcomes, "group_weighted_exact_at_8": weighted_exact,
                          "seconds": perf_counter() - panel_start}
        traces[panel] = {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}
    receipt = FOLDER / "breadth-retrieval.json"
    write_json(receipt, {"scope": "retrieval", "panels": results, "traces": traces, "examples": changed,
                         "seconds": perf_counter() - started})
    update_current(hill_metrics={f"{panel} · {policy} · {measure}": value for panel, stats in results.items()
                                for policy, scores in stats["summary"].items()
                                for measure, value in scores.items() if measure in
                                {"records", "with_candidates", "exact_at_8", "both_ambiguous_leaves"}},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)},
                   phase="Saved candidate coverage and format-specific regressions", device="cpu")


if __name__ == "__main__":
    main()
