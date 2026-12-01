"""Compare candidate lists through the normal CPU preview decision and JSON contract."""

import argparse
from collections import Counter
from math import isfinite
from pathlib import Path
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from hill_review_suggestions_intake import suggestions
from tasks.ezbaseclassification.deliverables.Cliscript.classify import (
    ABSTAIN, CHOICES, ReferenceClassifier, iter_file_products, load_reference, prompt,
)
from teacher import FOLDER, PROGRESS, update_current

from runtime.ingest import Product


class Comparison(ReferenceClassifier):
    def review_possibilities(self, result, product, requested, menu, scores, wider_menu):
        baseline = super().review_possibilities(result, product, requested, menu, scores, wider_menu)
        if not self.alternative or self.alternative == wider_menu:
            self.challenger = baseline
            return baseline
        symbols = CHOICES[:len(self.alternative)]
        messages = prompt(product, self.catalog, self.alternative, self.instructions, symbols=symbols,
                          unknown_choice_locales=self.recipe["catalog_option_aliases_for_unknown_language"])
        scored, _ = self.model.choose(messages, len(self.alternative))
        if scored.keys() != set(symbols + ABSTAIN) or not all(map(isfinite, scored.values())):
            raise ValueError("Invalid scores for the corroborated review shortlist")
        self.challenger = super().review_possibilities(
            baseline.copy(), product, requested, self.alternative, scored, self.alternative,
        )
        return baseline


def summarize(records, arm):
    counts = Counter()
    for row in records:
        choices = row[arm]
        expected = row["expected"]
        counts.update({"records": 1, "reviews": row["status"] == "needs_review", "suggestions": len(choices),
                       "with_suggestions": bool(choices)})
        if expected and row["reason"] == {"Code": "ambiguous_product"}:
            paths = [choice["path"] for choice in choices]
            counts.update({"eligible_reviews": 1, "exact_top_one": expected in paths[:1],
                           "exact_top_three": expected in paths[:3], "exact_offered": expected in paths})
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=30)
    reference = Comparison(*load_reference(), "cpu")
    if reference.catalog.version != config["catalog"] or reference.base_reference != progress["model"]:
        raise ValueError("The score trial must use the pinned CPU preview")
    observations = read_json(ROOT / config["retrieval"]["path"])["cohorts"]
    source = ROOT / config["source"]
    wd40 = {product.product_id: product for product in iter_file_products(source, source.suffix)}
    cohorts = {}
    pairs = 0
    deadline_reached = False
    for name, targets in config["selection"].items():
        cases = {case["id"]: case for case in observations[name]["records"]}
        measured = []
        for key in targets:
            if monotonic() >= stop:
                deadline_reached = True
                break
            case = cases[key]
            product = (wd40[key] if name == "wd40" else
                       Product(name, key, key, None, case["evidence"], case["language"]))
            if product.evidence != case["evidence"] or product.language != case["language"]:
                raise ValueError("The scored review must use identical product evidence")
            reference.alternative = case["options"][config["policy"]] if case["support"] in config["enabled_support"] else []
            reference.challenger = None
            before = reference.classify(product)
            after = reference.challenger or before
            primary = before["Classification"][0]
            if before["Classification"] != after["Classification"]:
                raise ValueError("A suggestions experiment changed the primary outcome")
            measured.append({"id": key, "group": case["group"], "expected": case["expected"],
                             "support": case["support"], "status": primary["Status"], "reason": primary["Reason"],
                             "primary": primary, "baseline": suggestions(before), "challenger": suggestions(after)})
            pairs += 1
            if pairs % 8 == 0:
                update_current(phase=f"Scored {pairs} matched CPU preview results", device="cpu",
                               hill_metrics={"paired cases": pairs})
        cohorts[name] = {"target": len(targets), "pairs": len(measured),
                         "families": len({row["group"] for row in measured}),
                         "scores": {arm: summarize(measured, arm) for arm in ("baseline", "challenger")},
                         "records": measured}
        if deadline_reached:
            break
    if not pairs:
        raise TimeoutError("No matching CPU cases finished")
    seconds = monotonic() - started
    report = {"backend": "cpu", "policy": config["policy"], "cohorts": cohorts, "pairs": pairs, "seconds": seconds,
              "complete": not deadline_reached, "pairs_per_minute": pairs * 60 / seconds}
    path = FOLDER / f"{config['id']}.json"
    write_json(path, report)
    update_current(phase=f"Scored {pairs} matched CPU review results", device="cpu",
                   hill_metrics={"paired cases": pairs, "pairs per minute": report["pairs_per_minute"]},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)})


if __name__ == "__main__":
    main()
