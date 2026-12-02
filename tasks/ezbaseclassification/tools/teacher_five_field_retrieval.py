"""Compare retrieval with and without supplier field names in the query."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.retrieval import ProductSearch
from teacher_wide_numeric import Catalog, WIDTH


def field_values(evidence):
    values = []
    for chunk in evidence.split(" | "):
        for _ in range(2):
            label, separator, content = chunk.partition(": ")
            if not separator or not content.strip() or len(label.split()) > 7 or len(label) > 55:
                break
            chunk = content
        values.append(chunk)
    return values


def proposal(search, evidence, language):
    values = field_values(evidence)
    rankings = [(1.0, " | ".join(values)[:830]), (0.9, values[0][:185])]
    if len(values) > 1:
        rankings.append((0.65, " ".join(values[1:])[:470]))
    scores = Counter()
    for weight, query in rankings:
        for index, (path, _) in enumerate(search.retrieve(query, 160, language), 1):
            scores[path] += weight / (40 + index)
    return sorted(scores, key=lambda path: (-scores[path], path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Input changed: {name}")
    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    search = ProductSearch(catalog)
    output = ROOT / config["directory"]
    total, results = 0, {}
    for cohort, path in config["panels"].items():
        methods = {"incumbent": [], **{str(keep): [] for keep in config["retained"]}}
        metrics = {arm: Counter(eligible=0, available=0, gains=0, losses=0) for arm in methods}
        differences = []
        for row in read_json(ROOT / path):
            baseline = row["paths"]
            expected = row["expected"]
            requested = proposal(search, row["evidence"], row["language"])
            ranks = {}
            for arm, rows in methods.items():
                menu = (baseline if arm == "incumbent" else
                        list(dict.fromkeys(baseline[:int(arm)] + requested + baseline))[:WIDTH])
                if len(menu) != WIDTH or len(set(menu)) != WIDTH:
                    raise ValueError("Expected 200 distinct catalog paths")
                rows.append({**row, "paths": menu})
                if expected:
                    rank = menu.index(expected) + 1 if expected in menu else None
                    ranks[arm] = rank
                    metrics[arm].update(eligible=1, available=rank is not None,
                                        gains=rank is not None and expected not in baseline,
                                        losses=rank is None and expected in baseline)
            if expected:
                total += 1
                if None in ranks.values() and any(rank is not None for rank in ranks.values()):
                    differences.append({"id": row["id"], "expected": expected, "ranks": ranks})
        artifacts = {}
        for arm, rows in methods.items():
            file = output / f"{cohort}-{arm}.json"
            write_json(file, rows)
            artifacts[arm] = {"path": file.relative_to(ROOT).as_posix(), "sha256": digest(file)}
        results[cohort] = {"metrics": metrics, "candidate_changes": differences, "artifacts": artifacts}
    elapsed = perf_counter() - started
    write_json(output / "results.json", {"paired_cases": total, "seconds": elapsed,
        "paired_cases_per_minute": total * 60 / elapsed, "panels": results, "width": WIDTH})


if __name__ == "__main__":
    main()
