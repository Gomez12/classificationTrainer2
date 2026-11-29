"""Compare complete category labels or alternative choices with archived CPU scores."""

import argparse
from collections import Counter
from math import isfinite
import os
from pathlib import Path
from time import monotonic

from baseline import prompt
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_archive import reference_key
from hill_confidence_fit import rows
from hill_full_catalog_path_compare import full_path_labels
from hill_model import assert_inputs, bounded_stop
from hill_rank_margin import choose
from tasks.ezbaseclassification.deliverables.Cliscript.classify import ReferenceClassifier, load_reference
from tasks.ezbaseclassification.deliverables.Cliscript.classify import terms
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_pasted_supplier import confidence_evidence
from teacher import FOLDER, PROGRESS, update_current

from runtime.ingest import Product


def compare(config, classifier, receipt, stop, alternative_menus):
    source = {row["id"]: row for row in rows(receipt["panel"])}
    baseline = rows(receipt["accepted"])
    if source.keys() != {row["id"] for row in baseline}:
        raise ValueError("The frozen panel and short hierarchy scores have different identities")
    profile = classifier.calibration
    if (receipt["catalog"] != classifier.catalog.version or profile is None
            or profile.identifier != config["profile_id"]):
        raise ValueError("The current preview differs from the signed hierarchy comparison")
    revision = classifier.base_reference["revision"]
    recipe = classifier.recipe
    policy = recipe["rank_margins"]
    counts = Counter()
    for previous in baseline:
        if alternative_menus is not None and previous["id"] not in alternative_menus:
            continue
        if monotonic() >= stop:
            raise TimeoutError("The complete hierarchy comparison did not fit in its bounded run")
        row = source[previous["id"]]
        if any(row[key] != previous[key] for key in ("group", "expected", "format", "language", "menu")):
            raise ValueError("The archived short score belongs to another article")
        if not previous["scores"]:
            raise ValueError("The selected comparison requires an actual source score")
        product = Product(row.get("source", "<frozen article>"), row.get("location", row["id"]),
                          row.get("product_id", row["id"]), row.get("supplier_id"), row["evidence"],
                          previous["choice_locale"], row.get("reason"))
        menu = previous["menu"]
        messages = prompt(product, classifier.catalog, menu, classifier.instructions,
                          unknown_choice_locales=recipe["catalog_option_aliases_for_unknown_language"])
        weights = recipe["checkpoint"]["files"]
        if reference_key(revision, weights, messages, menu, policy) != previous["reference_key"]:
            raise ValueError("The frozen source or short option prompt differs from the measured reference")
        proposed = menu if alternative_menus is None else alternative_menus[row["id"]]
        if (len(proposed) != len(menu) or len(set(proposed)) != len(menu)
                or any(leaf not in classifier.catalog.leaves for leaf in proposed)):
            raise ValueError("An alternate menu changed the option count or used a non-catalog class")
        if alternative_menus is None:
            alternative = full_path_labels(messages, menu, classifier.catalog, product.language)
        else:
            alternative = prompt(product, classifier.catalog, proposed, classifier.instructions,
                                 unknown_choice_locales=recipe["catalog_option_aliases_for_unknown_language"])
        scores, duration = classifier.model.choose(alternative, len(proposed))
        if scores.keys() != previous["scores"].keys() or not all(isfinite(value) for value in scores.values()):
            raise ValueError("The complete option prompt returned incompatible scores")
        answer = max(scores, key=scores.get)
        projected = choose({**previous, "menu": proposed, "scores": scores, "answer": answer}, policy)["prediction"]
        referred = False
        if projected and alternative_menus is not None and classifier.sold_subject is not None:
            normalized = confidence_evidence(product.evidence, terms)
            referred = classifier.sold_subject.contradicts(product.evidence, normalized, projected)
        if referred:
            projected = None
        expected, forbidden = row["expected"], row.get("forbidden_reference")
        counts.update({"pairs": 1, "short_issued": bool(previous["prediction"]),
                       "short_exact": bool(expected and previous["prediction"] == expected),
                       "complete_exact": bool(expected and projected == expected),
                       "short_forbidden": bool(forbidden and previous["prediction"] == forbidden),
                       "complete_forbidden": bool(forbidden and projected == forbidden),
                       "decision_agreement": previous["prediction"] == projected})
        if counts["pairs"] % 12 == 0:
            update_current(phase=f"Compared {counts['pairs']} matched catalog choices",
                           hill_metrics=dict(counts), device="cpu")
        outcome = {"scores": scores, "answer": answer, "prediction": projected,
                   "seconds": duration, "key": reference_key(revision, weights, alternative, proposed, policy)}
        key = "complete"
        if alternative_menus is not None:
            outcome.update(menu=proposed, role_review=referred)
            key = "challenger"
        yield {"id": row["id"], "group": row["group"], "forbidden_reference": forbidden,
               "reference": previous, key: outcome}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    began = monotonic()
    stop = bounded_stop(began, config, read_json(PROGRESS), reserve=28)
    os.environ.setdefault("HF_MODULES_CACHE", str(ROOT / ".artifacts/ezbaseclassification/web-test/transformers-modules"))
    classifier = ReferenceClassifier(*load_reference("cpu"), "cpu")
    classifier.warm()
    sources = config.get("short_score_receipts") or [config["short_scores"]]
    archives = [read_json(ROOT / path) for path in sources]
    proposals = ({row["id"]: row["candidate_menu"] for row in rows(config["menu_challenger"])
                  if row["candidate_menu"] != row["menu"]} if config.get("menu_challenger") else None)

    def comparisons():
        seen = set()
        for archived in archives:
            for pair in compare(config, classifier, archived, stop, proposals):
                if pair["id"] in seen:
                    raise ValueError("The score comparison reused a source identity")
                seen.add(pair["id"])
                yield pair
        if proposals is not None and seen != proposals.keys():
            raise ValueError("The changed option sets and matching source scores do not agree")

    output = FOLDER / f"{config['id']}.json"
    trace = persist(output.with_suffix(".jsonl.gz"), comparisons())
    write_json(output, {"catalog": classifier.catalog.version, "short_score_receipts": sources,
                        "panels": [archived["panel"] for archived in archives],
                        "trace": trace, "new_model_forwards": trace["records"],
                        "seconds": monotonic() - began})
    update_current(phase="Captured matched catalog choice scores without changing the active preview",
                   hill_metrics={"pairs": trace["records"]}, device="cpu",
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
