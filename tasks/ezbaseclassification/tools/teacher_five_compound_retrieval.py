"""Compare bounded lexical expansion at both edges of product compounds."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.retrieval import ProductSearch
from teacher_wide_numeric import Catalog, WIDTH
from teacher_wide_retrieval import views


class CompoundSearch(ProductSearch):
    def __init__(self, catalog):
        super().__init__(catalog)
        self.edges = defaultdict(list)
        for word in sorted(self.index):
            if word.isalpha():
                for length in range(4, min(12, len(word) - 2)):
                    for edge in {word[:length], word[-length:]}:
                        self.edges[edge].append(word)

    @lru_cache(maxsize=2048)
    def variants(self, token):
        original = dict(super().variants(token))
        if not token.isalpha() or len(token) < 4:
            return tuple(original.items())
        expanded = []
        if len(token) <= 11:
            expanded.extend(self.edges.get(token, ()))
        for length in range(4, min(12, len(token) - 2)):
            for edge in (token[:length], token[-length:]):
                if edge in self.index:
                    expanded.append(edge)
        ranked = sorted(set(expanded), key=lambda word: (-self.index[word][1], abs(len(token) - len(word)), word))
        for word in ranked[:10]:
            if word != token:
                original.setdefault(word, 0.58 + 0.12 * min(len(word), len(token)) / max(len(word), len(token)))
        return tuple(sorted(original.items()))


def supplement(row, search, protected):
    evidence, language = row["evidence"], row["language"]
    title, description = views(row)
    scores = Counter()
    queries = [(1.0, evidence[:700])]
    if title:
        queries.append((1.05, title[:220]))
    if description and description != evidence:
        queries.append((0.70, description[:380]))
    for weight, query in queries:
        for index, (leaf, _) in enumerate(search.retrieve(query, 130, language), 1):
            scores[leaf] += weight / (36 + index)
    ordered = sorted(scores, key=lambda key: (-scores[key], key))
    baseline = row["paths"]
    return list(dict.fromkeys(baseline[:protected] + ordered + baseline))[:WIDTH]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Input changed: {name}")
    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    lexical, compounds = ProductSearch(catalog), CompoundSearch(catalog)
    directory = ROOT / config["directory"]
    report = {}
    total = 0
    for cohort, filename in config["panels"].items():
        decisions = {name: [] for name in ("reference", "query-views", "compounds")}
        metrics = {name: Counter(eligible=0, top_200=0, top_50=0, gains=0, losses=0) for name in decisions}
        cases = []
        for row in read_json(ROOT / filename):
            baseline = row["paths"]
            menus = {"reference": baseline,
                     "query-views": supplement(row, lexical, config["protected_prefix"]),
                     "compounds": supplement(row, compounds, config["protected_prefix"])}
            ranks = {}
            expected = row["expected"]
            for name, menu in menus.items():
                if len(menu) != WIDTH or len(set(menu)) != WIDTH:
                    raise ValueError("Expected 200 different candidate paths")
                decisions[name].append({**row, "paths": menu})
                if expected:
                    rank = menu.index(expected) + 1 if expected in menu else None
                    ranks[name] = rank
                    metrics[name].update(eligible=1, top_200=rank is not None, top_50=rank is not None and rank <= 50,
                                         gains=rank is not None and expected not in baseline,
                                         losses=rank is None and expected in baseline)
            if ranks:
                total += 1
                if None in ranks.values():
                    cases.append({"id": row["id"], "expected": expected, "language": row["language"], "ranks": ranks})
        artifacts = {}
        for name, board in decisions.items():
            path = directory / f"{cohort}-{name}.json"
            write_json(path, board)
            artifacts[name] = {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}
        report[cohort] = {"metrics": metrics, "candidate_changes": cases, "artifacts": artifacts}
    elapsed = perf_counter() - started
    write_json(directory / "results.json", {"width": WIDTH, "paired_cases": total,
        "paired_cases_per_minute": total * 60 / elapsed, "seconds": elapsed, "panels": report})


if __name__ == "__main__":
    main()
