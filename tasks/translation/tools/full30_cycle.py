"""Experimentally select a translation using source-only round-trip evidence."""

from collections import Counter
import re

from experiment import critical, evaluate


def values(text):
    normalized = Counter()
    for token, count in critical(text).items():
        normalized[re.sub(r"(?<=\d),(?=\d)", ".", token)] += count
    return normalized


def select_cycle(model, tokenizer, arms):
    """Override the reference only when a candidate has stronger source evidence."""
    parents = list(arms["expanded"])
    origins = {}
    requests = []
    for arm, records in arms.items():
        for index, row in enumerate(records):
            if not row["translation"]:
                continue
            key = index, row["translation"]
            if key not in origins:
                origins[key] = len(requests)
                requests.append({**row, "sourcelanguage": row["targetlanguage"],
                                 "targetlanguage": row["sourcelanguage"], "text": row["translation"],
                                 "reference": row["text"]})
    reconstructed = evaluate(model, tokenizer, requests)
    changes = Counter()
    for index, original in enumerate(parents):
        text = original["text"]
        baseline = original["translation"]
        expected = values(text)
        index_baseline = origins.get((index, baseline))
        score_base = (reconstructed[index_baseline]["character_similarity"]
                      if index_baseline is not None else 0)
        valid_base = bool(baseline) and values(baseline) == expected
        best, best_score, chosen = original, score_base, "expanded"
        for name, rows in arms.items():
            candidate = rows[index]
            translated = candidate["translation"]
            if (name == "expanded" or translated == baseline or not translated
                    or values(translated) != expected):
                continue
            score = reconstructed[origins[index, translated]]["character_similarity"]
            delta = 0.08 if valid_base else -0.04
            if score >= score_base + delta and (chosen == "expanded" or score > best_score):
                best, best_score, chosen = candidate, score, name
        parents[index] = {**best, "selected_arm": chosen, "backtranslation_similarity": best_score}
        changes.update([chosen])
    return parents, changes
