"""Probe position-independent scoring of official short category phrases."""

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
import sys
from time import monotonic

from archive_trial import reader
from breadth_trial import load_panel, recorded_predictions
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from score_diagnostics_trial import replay
from title_trial import predicted


INSTRUCTIONS = (
    "Classify the physical article delivered by the supplier. Use the article evidence literally. "
    "State the specific official category name followed by its product family."
)
EMPTY = "No article details supplied."


class ChoiceEvidence:
    def __init__(self, model):
        self.model = model

    def choose(self, conversation, count):
        scores, seconds = self.model.choose(conversation, count)
        self.evidence = json.loads(conversation[-1]["content"])["product"]
        self.scores = scores.copy()
        return scores, seconds


class PhraseScore:
    def __init__(self, model):
        self.base = model
        self.torch = model.torch
        self.neutral_scores = {}

    def prefix(self, evidence, locale):
        body = json.dumps({"article_evidence": evidence, "requested_category_language": locale},
                          ensure_ascii=False)
        body = body.replace("<", "\\u003c").replace(">", "\\u003e")
        ids = self.base.encode([{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": body}])
        with self.torch.inference_mode():
            return self.base.model(**ids, use_cache=True, logits_to_keep=1)

    def scores(self, prefix, phrase):
        ids = self.base.tokenizer(phrase, add_special_tokens=False, return_tensors="pt")["input_ids"]
        ids = ids.to(self.base.device)
        if not 1 <= ids.shape[1] <= 64:
            raise ValueError("Expected a short official category phrase")
        with self.torch.inference_mode():
            suffix = self.base.model(input_ids=ids[:, :-1], past_key_values=deepcopy(prefix.past_key_values),
                                     use_cache=True, logits_to_keep=ids.shape[1] - 1) if ids.shape[1] > 1 else None
            logits = (self.torch.cat((prefix.logits[0], suffix.logits[0]), dim=0)
                      if suffix is not None else prefix.logits[0])
            probabilities = logits.log_softmax(dim=-1, dtype=self.torch.float32)
            return float(probabilities.gather(1, ids.T).mean().item())

    def rank(self, evidence, labels, locale):
        input_prefix = self.prefix(evidence, locale)
        neutral_prefix = None
        result = {}
        for leaf, phrase in labels.items():
            key = locale, phrase
            if key not in self.neutral_scores:
                if neutral_prefix is None:
                    neutral_prefix = self.prefix(EMPTY, locale)
                self.neutral_scores[key] = self.scores(neutral_prefix, phrase)
            conditional = self.scores(input_prefix, phrase)
            result[leaf] = {"conditional": conditional, "lift": conditional - self.neutral_scores[key]}
        return result


def stratum(expected, prior):
    if prior["prediction"] == expected:
        return "existing_correct"
    return "first_option_miss" if prior["candidates"][0] == expected else "other_option_miss"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    archive = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    deadline = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=20)
    counts, seconds = Counter(), []
    result = {"round": spec["round"], "hypothesis": spec["hypothesis"], "status": "running",
              "started_at": now(), "metrics": {}, "phrase_diagnostic": counts, "release_eligible": False}

    def publish(phase):
        result.update(phase=phase, updated_at=now(), median_probe_seconds=median(seconds) if seconds else None,
                      peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{spec['round']:02}.json", result)
        page(report, archive, result)

    publish("Loading the pinned release and prior outcomes")
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    fingerprint = digest(bundle / "manifest.json")
    if fingerprint != spec["reference"]["manifest_sha256"] or len(spec["panels"]) != 1:
        raise ValueError("The diagnostic requires one pinned release and panel")
    package = "category_phrase_runtime"
    parse_file = reader(bundle, package)
    classifier = import_module(f"{package}.classifier").Classifier(bundle, args.model_dir)
    classifier.warm()
    result["device"] = classifier.model.device
    semantic = import_module(f"{package}.semantic")
    search = import_module(f"{package}.legacy_article_search").LegacyArticleSearch(
        classifier.search, "legacy_article_confirmed")
    scorer = PhraseScore(classifier.model)
    observer = ChoiceEvidence(classifier.model)
    classifier.model = observer
    suite, panel = next(iter(spec["panels"].items()))
    rows, products = load_panel(panel, spec["sample_seed"], parse_file, classifier, manifest, folder)
    prior = recorded_predictions(spec, fingerprint, result["device"])[suite]
    sampled = {}
    for row in rows:
        expected = row["expected"]
        original = prior[row["id"]]
        if expected and original["model_seconds"] is not None and expected in original["candidates"]:
            sampled.setdefault(stratum(expected, original), []).append(row)
    options = spec["cases_per_stratum"]
    if options.keys() - sampled.keys():
        raise ValueError("The configured sampling strata are unavailable")
    cases = []
    for key, size in options.items():
        ranked = sorted(sampled[key], key=lambda row: sha256(f"{spec['probe_seed']}:{row['id']}".encode()).digest())
        cases.extend(ranked[:size])
    cases.sort(key=lambda row: sha256(f"interleave:{spec['probe_seed']}:{row['id']}".encode()).digest())
    result["scope"] = {"panel": suite, "planned": len(cases), "groups": len({row["group"] for row in cases}),
                       "families": len({row["expected"].rsplit("/", 1)[0] for row in cases}),
                       "strata": dict(Counter(stratum(row["expected"], prior[row["id"]]) for row in cases)),
                       "dataset_sha256": panel["native_review"]["sha256"]}
    source = folder / f"diagnostics-{spec['round']:02}.jsonl"
    publish("Scoring the unchanged shortlist without answer letters")
    with source.open("x", encoding="utf-8") as output:
        for row in cases:
            if monotonic() >= args.deadline - 20 or datetime.now(timezone.utc) >= deadline:
                break
            product = products[row["id"]]
            expected = row["expected"]
            original = prior[row["id"]]
            ranked = search.retrieve_product(product, classifier.config["hybrid_limit"])
            leaves = [leaf for leaf, _ in ranked]
            if leaves != original["candidates"]:
                raise ValueError("Fresh retrieval changed the candidate list")
            started = monotonic()
            answer, trace = classifier.classify(product)
            status, leaf = predicted(answer)
            if (status, leaf) != (original["status"], original["prediction"]) or trace["model_seconds"] is None:
                raise ValueError("The original choice and status must reproduce the frozen result")
            _, raw_choice, _ = replay(observer.scores, ranked, classifier.config, semantic.CHOICES,
                                      semantic.ABSTAIN, "normal")
            raw_winner = leaves[semantic.CHOICES.index(raw_choice)] if raw_choice != semantic.ABSTAIN else None
            locale = product.language.split("-", 1)[0]
            labels = {}
            for path in leaves:
                tag = classifier.catalog.language(locale, path)
                family, name = classifier.catalog.labels(path, tag)[-2:]
                labels[path] = f" {name} | {family}"
            scores = scorer.rank(observer.evidence, labels, locale)
            ranked_views = {key: sorted(leaves, key=lambda label: -scores[label][key])
                            for key in ("conditional", "lift")}
            seconds.append(monotonic() - started)
            counts["paired"] += 1
            counts["baseline_exact_issued"] += leaf == expected
            counts["baseline_rank_one"] += raw_winner == expected
            counts["lexical_rank_one"] += leaves[0] == expected
            for key, leaders in ranked_views.items():
                counts[f"{key}_rank_one"] += leaders[0] == expected and scores[leaders[0]][key] > scores[leaders[1]][key]
                counts[f"{key}_rank_three"] += expected in leaders[:3]
            output.write(json.dumps({"id": row["id"], "group": row["group"], "expected": expected,
                                     "stratum": stratum(expected, original), "baseline": leaf,
                                     "lexical_rank": leaves, "baseline_choice": raw_winner,
                                     "scores": scores, "ranked": ranked_views,
                                     "seconds": seconds[-1]}) + "\n")
            output.flush()
            if counts["paired"] % 2 == 0:
                publish(f"Position-independent category scoring · {counts['paired']}/{len(cases)}")
    result["status"] = "measured" if counts["paired"] == len(cases) else "partial"
    publish("Saved category ranking evidence without changing deployed decisions")


if __name__ == "__main__":
    main()
