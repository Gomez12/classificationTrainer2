"""Measure whether ambiguous decisions have a supported path among their first five options."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference, terms
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_features import label_support
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_pasted_supplier import confidence_evidence
from teacher import FOLDER, update_current

from runtime.role_retrieval import product_fields


def support_rank(row, article, labels):
    recovered = confidence_evidence(article["evidence"], terms)
    title, description, traits = product_fields(recovered)
    title_words = set(terms(title))
    all_words = set(terms(" ".join((title, description, traits))))
    ratings = {}
    for index, path in enumerate(row["menu"]):
        captions = labels[path]
        title_overlap = max(label_support(words, title_words) for words in captions)
        article_overlap = max(label_support(words, all_words) for words in captions)
        ratings[path] = row["scores"][chr(ord("A") + index)] + title_overlap + 0.35 * article_overlap
    return sorted(ratings, key=ratings.get, reverse=True)


def measure(cohort, archive, labels):
    originals = {row["id"]: row for row in rows(archive["panel"])}
    outcomes = rows(archive["accepted"])
    if originals.keys() != {row["id"] for row in outcomes}:
        raise ValueError("The ambiguity inputs and score records have different article IDs")
    counts, scope = Counter(), []
    for row in outcomes:
        disposition = row["reason"]
        if isinstance(disposition, dict):
            disposition = disposition.get("Code")
        counts["articles"] += 1
        if row["status"] != "needs_review" or disposition != "ambiguous_product":
            continue
        article = originals[row["id"]]
        if any(row[key] != article[key] for key in ("expected", "group", "format", "menu")):
            raise ValueError("The ambiguity replay received different product evidence or decisions")
        menu = row["menu"]
        letters = [chr(ord("A") + index) for index in range(len(menu))]
        if set(row["scores"]) != set(letters) | {"X"} or row["answer"] == "X":
            raise ValueError("An ambiguity record lacks a matching candidate score table")
        raw = sorted(zip(menu, letters), key=lambda pair: row["scores"][pair[1]], reverse=True)
        rankers = {"model": [path for path, _ in raw], "menu": menu, "support": support_rank(row, article, labels)}
        target = row["expected"]
        ranks = {name: order.index(target) + 1 if target in order else None for name, order in rankers.items()}
        counts.update({"ambiguous": 1, "eligible": bool(target), "eligible_offered": target in menu,
                       "controls": not target, "candidate_count": len(menu)})
        for name, rank in ranks.items():
            for width in (1, 3, 5):
                counts[f"{name}_top_{width}"] += rank is not None and rank <= width
        scope.append({
            "id": row["id"], "group": row["group"], "cohort": cohort, "format": row["format"],
            "language": row["fixture_language"], "target": target, "in_menu": target in menu,
            "rank": ranks, "head": {name: order[:5] for name, order in rankers.items()},
        })
    return counts, scope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    began = monotonic()
    _, _, catalog, _, _, _ = load_reference("cpu")
    labels = {leaf: [set(terms(label)) for label in catalog.nodes[leaf].values()] for leaf in catalog.leaves}
    total, reports, trace = Counter(), {}, []
    for cohort, path in config["cohorts"].items():
        doc = read_json(ROOT / path)
        if doc["catalog"] != catalog.version:
            raise ValueError("The ambiguity score archive belongs to another catalog")
        counts, records = measure(cohort, doc, labels)
        total.update(counts)
        reports[cohort] = counts
        trace.extend(records)
    if len({row["id"] for row in trace}) != len(trace):
        raise ValueError("The ambiguity audit reused candidate decisions")
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"catalog": catalog.version, "cohorts": reports, "total": total,
                        "trace": persist(output.with_suffix(".jsonl.gz"), trace),
                        "new_model_forwards": 0, "seconds": monotonic() - began})
    update_current(phase="Audited top-five coverage on archived ambiguous decisions",
                   hill_metrics=dict(total), device="cpu",
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
