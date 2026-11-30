"""Identify actionable errors in matched Teacher archive replays."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_teacher_archive_replay import archive_index, branch


def raw_choice(row):
    menu = row["menu"]
    answer = row["answer"]
    return menu[ord(answer) - ord("A")] if answer in "ABCDEFGH"[:len(menu)] else None


def classify_error(row):
    expected = row["expected"]
    prediction = row["prediction"]
    if not expected:
        return "control received a class" if prediction else None
    if prediction == expected:
        return None
    if expected not in row["menu"]:
        return "exact option absent"
    if prediction:
        if prediction.rpartition("/")[0] == expected.rpartition("/")[0]:
            return "exact was offered, wrong sibling issued"
        return "exact was offered, wrong family issued"
    if raw_choice(row) == expected:
        reason = (row.get("reason") or {}).get("Code") or "unknown reason"
        return f"exact scored first, review ({reason})"
    return "exact was offered, other top option or review symbol"


def score_gap(row):
    top = sorted(row["scores"].values(), reverse=True)
    return top[0] - top[1] if len(top) >= 2 else None


def analyze(decisions, historical, cases):
    errors = defaultdict(list)
    by_language = defaultdict(Counter)
    by_source = defaultdict(Counter)
    by_branch = defaultdict(Counter)
    for row in decisions:
        error = classify_error(row)
        if not error:
            continue
        original = cases[row["id"]]
        baseline = historical[row["id"]]
        detail = {
            "id": row["id"], "expected": row["expected"], "prediction": row["prediction"],
            "prior_teacher_prediction": baseline["prediction"],
            "same_menu_as_teacher": baseline["menu"] == row["menu"],
            "reason": row["reason"], "gap": score_gap(row), "raw_choice": raw_choice(row),
            "group": row["group"], "language": row["fixture_language"], "format": row["format"],
            "source": original.get("source"), "evidence": original["evidence"],
        }
        errors[error].append(detail)
        by_language[row["fixture_language"]][error] += 1
        by_source[original.get("source") or "Unknown"][error] += 1
        by_branch[branch(row)][error] += 1
    result = {}
    for name, details in sorted(errors.items(), key=lambda item: (-len(item[1]), item[0])):
        gaps = [item["gap"] for item in details if item["gap"] is not None]
        sample = []
        sampled = set()
        for item in details:
            stratum = item["source"], item["language"], item["group"].split("/", 1)[0]
            if stratum in sampled:
                continue
            sample.append(item)
            sampled.add(stratum)
            if len(sample) == 12:
                break
        result[name] = {
            "cases": len(details), "groups": len({item["group"] for item in details}),
            "teacher_was_exact_for_eligible": sum(bool(item["expected"]) and item["prior_teacher_prediction"] == item["expected"]
                                                   for item in details),
            "teacher_had_same_menu": sum(item["same_menu_as_teacher"] for item in details),
            "median_top_two_gap": median(gaps) if gaps else None,
            "examples": sample,
        }
    return {"cases": len(decisions), "errors": result, "by_language": by_language,
            "by_source": by_source, "by_branch": by_branch}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config, replay = map(read_json, (args.config, args.replay))
    corpus = rows(config["corpus"])
    lookup = {row["id"]: row for row in corpus}
    coverage = config["coverage_configuration"]
    path = ROOT / coverage["path"]
    if digest(path) != coverage["sha256"] or replay["source_archive"] != config["corpus"]:
        raise ValueError("The archive and coverage definitions must match the replay")
    historical = archive_index(corpus, read_json(path)["model_traces"])
    result = analyze(rows(replay["accepted"]), historical, lookup)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
