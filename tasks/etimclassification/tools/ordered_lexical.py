"""Learn class ranking from measurable title and catalog phrase agreement."""

import argparse
from collections import Counter
from functools import lru_cache
from math import log1p
import re
from time import monotonic

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from runtime.decisions import compact, label
from tools.ordered_anchors import load_anchors, title_anchor
from tools.prepare_cases import ARTIFACTS
from tools.rank_lexicon import load
from tools.retrieval_session import checked_rows, checksum, read_json, save_json


PURPOSE = re.compile(r"\b(?:für|pour|voor|for|passend|compatible|geeignet)\b", re.I)


def observed_pairs(rows):
    for row in rows:
        evidence = next(line.removeprefix("Product: ") for line in row["prompt"].splitlines()
                        if line.startswith("Product: "))
        yield row, evidence, row["proposed_class"]


def subject(evidence):
    title = evidence.split(" | ", 1)[0][:168].strip()
    head = PURPOSE.split(title, maxsplit=1)[0].strip()
    return title, head or title


class Terms:
    def __init__(self, catalogs, anchors):
        self.catalogs = catalogs
        self.anchors = anchors

    @lru_cache(maxsize=26000)
    def phrases(self, release, code, locale):
        entry = self.catalogs[release]["Class"][code]
        labels = [label(entry, locale), label(entry, "en"), *entry["labels"].values()]
        return tuple(dict.fromkeys(compact(term) for term in [*labels, *entry["synonyms"][:20]]
                                   if compact(term)))

    def design(self, pairs, encoder):
        evidence, top, leads, documents, known = [], [], [], [], []
        best_title, best_head, best_body = [], [], []
        for row, text, code in pairs:
            title, head = subject(text)
            phrases = self.phrases(row["version"], code, row["locale"])
            clean, short, prefix = (compact(value) for value in (text, title, head))
            evidence.append(clean)
            top.append(short)
            leads.append(prefix)
            documents.append(" ".join(phrases))
            words = [set(x.split()) for x in (short, prefix, clean)]
            def agreement(tokens, padded):
                return max((len(tokens & set(phrase.split())) / max(1, len(phrase.split()))
                            for phrase in phrases), default=0), max(
                    (len(phrase.split()) for phrase in phrases if f" {phrase} " in padded), default=0)
            best_title.append(agreement(words[0], f" {short} "))
            best_head.append(agreement(words[1], f" {prefix} "))
            best_body.append(agreement(words[2], f" {clean} "))
            known.append(title_anchor(row["locale"], text, [code], self.anchors) == code)
        vectors = encoder.transform(documents)
        cosines = []
        for view in (top, leads, evidence):
            similarities = encoder.transform(view).multiply(vectors).sum(axis=1)
            cosines.append(np.asarray(similarities).ravel())
        return np.column_stack((*cosines, best_title, best_head, best_body, known))


def training_design(pairs, terms):
    texts = []
    for row, evidence, code in pairs:
        title, head = subject(evidence)
        texts.extend([compact(title), compact(head), compact(evidence),
                      " ".join(terms.phrases(row["version"], code, row["locale"]))])
    encoder = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    encoder.fit(texts)
    return terms.design(pairs, encoder), encoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    cfg = read_json(parser.parse_args().config)
    raw = read_json(ARTIFACTS / "catalogs.json")
    display, _ = load(cfg["lexicon"], raw)
    terms = Terms(display, load_anchors(cfg["anchors"], raw))
    train = checked_rows(cfg["training"])
    validation = checked_rows(cfg["validation"])
    matrix, encoder = training_design(list(observed_pairs(train)), terms)
    estimator = make_pipeline(StandardScaler(), LogisticRegression(C=.6, max_iter=500))
    estimator.fit(matrix, [r["target"] == "fits" for r in train])
    observed = estimator.predict(terms.design(list(observed_pairs(validation)), encoder))
    truth = np.array([r["target"] == "fits" for r in validation])
    diagnostics = {"positive_correct": int((observed & truth).sum()),
                   "positive_cases": int(truth.sum()), "negative_correct": int((~observed & ~truth).sum()),
                   "negative_cases": int((~truth).sum())}
    model_path = ARTIFACTS / (cfg["id"] + ".joblib")
    joblib.dump({"encoder": encoder, "estimator": estimator}, model_path)
    print("Held-out lexical propositions", diagnostics, flush=True)
    output = {}
    for spec in cfg["development"]:
        filename = ARTIFACTS / spec["path"]
        if checksum(filename) != spec["sha256"]:
            raise ValueError("Class development artifact changed")
        for panel, data in read_json(filename)["panels"].items():
            name = spec["name"] + "/" + panel
            start = monotonic()
            arm = data["arms"]["challenger"]
            rows = arm.get("rows", data.get("rows"))
            previous = arm["outcomes"]
            counts, details = Counter(), []
            for offset in range(0, len(rows), 12):
                batch = rows[offset:offset+12]
                menus = [r["menus"]["wide"] for r in batch]
                pairs = [(r, r["evidence"], code) for r, menu in zip(batch, menus, strict=True) for code in menu]
                margins = iter(estimator.decision_function(terms.design(pairs, encoder)))
                for row, menu, incumbent in zip(batch, menus, previous[offset:offset+12], strict=True):
                    scores = {code: float(next(margins)) for code in menu}
                    rank = max(menu, key=lambda code: scores[code] - .45 * log1p(menu.index(code)))
                    expected, base = row["class_id"], incumbent["class_id"]
                    prior = scores[base] if base else float("-inf")
                    proposals = {"incumbent": base, "lexical_only": rank}
                    for threshold in (0., 1., 2.):
                        proposals[f"guard_{threshold:g}"] = rank if (
                            scores[rank] >= threshold and scores[rank] > prior + .4
                        ) else base
                    counts.update(cases=1, offered=expected in scores)
                    counts.update({key: candidate == expected for key, candidate in proposals.items()})
                    details.append({"version":row["version"],"expected":expected,"predictions":proposals})
            output[name] = {"metrics": counts, "details": details,
                            "paired_cases_per_minute": len(rows) * 60 / (monotonic()-start)}
            print(name, counts, flush=True)
            save_json(ARTIFACTS / (cfg["id"] + ".json"), {"internal_validation": diagnostics,
                      "model_sha256": checksum(model_path), "panels": output})


if __name__ == "__main__":
    main()
