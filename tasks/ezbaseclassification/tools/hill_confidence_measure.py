"""Measure raw choice scores through the actual preview CLI classifier."""

import argparse
from dataclasses import replace
import os
from pathlib import Path
from time import monotonic

from baseline import prompt, summarize
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_model import assert_inputs, bounded_stop
from hill_confidence_archive import reference_key
from tasks.ezbaseclassification.deliverables.Cliscript.classify import ReferenceClassifier, load_reference
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence import ConfidenceProfile
from teacher import FOLDER, PROGRESS, update_current

from runtime.ingest import Product


class ScoreRecordingClassifier(ReferenceClassifier):
    score_cache = None
    score_cache_hits = 0
    new_model_forwards = 0

    def warm(self):
        super().warm()
        choose = self.model.choose

        def record(conversation, count):
            key = None
            cached = None
            if self.score_cache is not None:
                key = reference_key(self.base_reference["revision"], self.recipe["checkpoint"]["files"],
                                    conversation, self.case_menu, self.recipe["rank_margins"])
                cached = self.score_cache.get(key)
            if cached is not None:
                scores, seconds = cached, 0.0
                self.score_cache_hits += 1
            else:
                scores, seconds = choose(conversation, count)
                self.new_model_forwards += 1
                if key is not None:
                    self.score_cache[key] = scores
            self.decision = (conversation, scores, seconds)
            return scores, seconds

        self.model.choose = record

    def measure(self, row):
        self.decision = None
        self.case_menu = row["menu"]
        product = Product(row.get("source", "<frozen article>"), row.get("location", row["id"]),
                          row.get("product_id", row["id"]), row.get("supplier_id"), row["evidence"],
                          row["language"], row.get("reason"))
        result = self.classify(product)
        entry = result["Classification"][0]
        detail = entry["EzBaseClassification"]
        leaf = "/".join(detail[f"Classification{level}Id"] for level in range(1, 5)) if detail else None
        nullable_reason = entry["Reason"]
        if entry["Status"] == "error":
            raise ValueError(f"Preview measurement returned an error: {nullable_reason}")
        menu = row["menu"]
        locale = product.language
        if locale == "und" and self.choice_locale and self.choice_locale.match(product.evidence) == self.typed_locale:
            locale = self.typed_locale
        key = None
        answer = "X"
        scores, seconds = {}, 0.0
        if self.decision:
            actual_prompt, scores, seconds = self.decision
            aliases = self.recipe["catalog_option_aliases_for_unknown_language"]
            frozen_prompt = prompt(replace(product, language=locale), self.catalog, menu, self.instructions,
                                   unknown_choice_locales=aliases)
            if actual_prompt != frozen_prompt or len(scores) != len(menu) + 1:
                raise ValueError("The CLI changed options or prompt after the panel was frozen")
            key = reference_key(self.base_reference["revision"], self.recipe["checkpoint"]["files"],
                                actual_prompt, menu, self.recipe["rank_margins"])
            answer = max(scores, key=scores.get)
        return {
            **{name: row[name] for name in ("id", "group", "expected", "kind", "format", "language", "fixture_language")},
            "menu": menu, "answer": answer, "scores": scores, "seconds": seconds,
            "prediction": leaf, "choice_locale": locale, "reference_key": key,
            "status": entry["Status"], "reason": nullable_reason, "confidence": entry["Confidence"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=22)
    os.environ.setdefault("HF_MODULES_CACHE", str(ROOT / ".artifacts/ezbaseclassification/web-test/transformers-modules"))
    meta, recipe, catalog, adapter, typed_locale, profile = load_reference("cpu")
    if candidate := config.get("calibration"):
        fit = read_json(ROOT / candidate["fit"])["profiles"][candidate["candidate"]]
        profile = ConfidenceProfile.from_dict(candidate["id"], fit)
    if (catalog.version != config["catalog"] or recipe["checkpoint"] != config["adapter"]
            or recipe["rank_margins"] != config["rank_margins"]):
        raise ValueError("The loaded classifier differs from the registered reference")
    classifier = ScoreRecordingClassifier(meta, recipe, catalog, adapter, typed_locale, profile, "cpu")
    if config.get("reuse_identical_scores"):
        classifier.score_cache = {}
        for path in config.get("reuse_score_receipts", ()):
            archive = read_json(ROOT / path)
            if archive["catalog"] != catalog.version:
                raise ValueError("A cached score belongs to a different catalogue")
            for record in rows(archive["accepted"]):
                if key := record["reference_key"]:
                    scores = classifier.score_cache.setdefault(key, record["scores"])
                    if scores != record["scores"]:
                        raise ValueError("Cached model scores disagree for one fingerprint")
    if classifier.base_reference != progress["model"]:
        raise ValueError("The preview loaded a different base model")
    cases = rows(config["panel"])
    measured = []
    for number, row in enumerate(cases, start=1):
        if monotonic() >= stop:
            raise TimeoutError(f"Measured {len(measured)} of {len(cases)} cases before the model budget expired")
        outcome = classifier.measure(row)
        has_probability = outcome["confidence"] is not None
        if profile is not None and has_probability != (outcome["status"] == "classified"):
            raise ValueError("The preview stored a probability on the wrong decision status")
        measured.append(outcome)
        if number % 20 == 0:
            update_current(phase=f"Scored {number} of {len(cases)} articles through the preview classifier",
                           hill_metrics=summarize(measured), device="cpu")
    output = FOLDER / f"{config['id']}.json"
    report = {
        "catalog": catalog.version, "panel": config["panel"],
        "accepted": persist(output.with_suffix(".jsonl.gz"), measured),
        "decision_metrics": summarize(measured), "new_model_forwards": classifier.new_model_forwards,
        "score_cache_hits": classifier.score_cache_hits,
        "confidence_profile": profile.identifier if profile else None, "seconds": monotonic() - started,
    }
    write_json(output, report)
    update_current(phase=f"Measured all {len(measured)} frozen articles through the preview CLI classifier",
                   hill_metrics=report["decision_metrics"],
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
