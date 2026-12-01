"""Audit where a 200-path model loses useful review suggestions."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_model import assert_inputs
from teacher import FOLDER, update_current


def rank_band(index):
    for boundary in (1, 3, 10, 25, 50, 100, 200):
        if index <= boundary:
            return str(boundary)
    return "absent"


def audit(cases):
    counts = defaultdict(Counter)
    profiles = defaultdict(Counter)
    retrieval = Counter()
    differences = Counter()
    examples = []
    for row in cases:
        expected, paths, arms = row["expected"], row["paths"], row["arms"]
        if len(paths) != 200 or len(set(paths)) != 200:
            raise ValueError(f"Expected a complete 200-path prompt for {row['id']}")
        offered = paths.index(expected) + 1 if expected in paths else 201
        parent = expected.rpartition("/")[0] if expected else None
        if expected:
            retrieval.update(eligible=1, top1=int(offered == 1), top10=int(offered <= 10),
                             covered=int(offered <= 200))
        old = arms["original"]
        ranks = {}
        for arm, result in arms.items():
            scores = result["scores"]
            if len(scores) != 201:
                raise ValueError(f"Expected 201 numeric scores for {row['id']}")
            order = sorted(range(200), key=lambda position: scores[position + 1], reverse=True)
            ranked = [paths[position] for position in order]
            rank = ranked.index(expected) + 1 if offered <= 200 else 201
            ranks[arm] = rank
            for scope in ("all", row["cohort"], "retrieval-" + rank_band(offered) if expected else "controls"):
                c = counts[arm, scope]
                c.update(eligible=int(bool(expected)), top1=int(rank == 1), top3=int(rank <= 3), top10=int(rank <= 10),
                         top25=int(rank <= 25), covered=int(offered <= 200),
                         correct=int(bool(expected and result["prediction"] == expected)),
                         wrong=int(bool(expected and result["prediction"] and result["prediction"] != expected)),
                         right_review=int(not expected and not result["prediction"]), controls=int(not expected))
            if expected and rank > 10:
                if offered > 200:
                    reason = "omitted"
                elif any(path.rpartition("/")[0] == parent for path in ranked[:10]):
                    reason = "sibling_present"
                else:
                    reason = "family_absent"
                profiles[arm][reason] += 1
            if expected and not old["prediction"]:
                counts[arm, "original_deferred"].update(eligible=1, top1=int(rank == 1), top10=int(rank <= 10))
        if expected:
            before, after = ranks["original"], ranks["candidate"]
            differences.update({"enter_top10": int(before > 10 >= after), "leave_top10": int(after > 10 >= before),
                                "enter_top1": int(before > 1 == after), "leave_top1": int(after > 1 == before)})
            if after > 10 or before > 10 >= after:
                examples.append({"id": row["id"], "cohort": row["cohort"], "locale": row["language"],
                                 "expected": expected, "retrieval_rank": offered, "ranks": ranks,
                                 "top_paths": {arm: result["ranked"][:3] for arm, result in arms.items()}})
    return {"counts": {arm: {scope: count for (name, scope), count in counts.items() if name == arm}
                       for arm in cases[0]["arms"]}, "top10_failures": profiles, "paired_changes": differences,
            "retrieval": retrieval,
            "examples": examples, "groups": len({row["group"] for row in cases}),
            "families": len({row["expected"].rpartition("/")[0] for row in cases if row["expected"]}),
            "median_tokens": median(row["tokens"] for row in cases)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    start = monotonic()
    cases = [row for descriptor in config["traces"] for row in rows(descriptor)]
    if not cases or len(cases) != len({row["id"] for row in cases}):
        raise ValueError("An archived panel must have distinct product IDs")
    result = audit(cases)
    result["seconds"] = monotonic() - start
    output = FOLDER / f"{config['id']}.json"
    write_json(output, result)
    update_current(phase=f"Audited suggestion ranking on {len(cases)} previously compared 200-path products",
                   device="cpu", hill_metrics={"paired cases": len(cases),
                                               "pairs per minute": 60 * len(cases) / result["seconds"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
