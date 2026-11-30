"""Test whether explicit supplied-item evidence prevents sibling classification errors."""

import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

from baseline import summarize
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_archive import reference_key
from hill_confidence_fit import rows
from hill_confidence_measure import load_reference
from hill_evaluate import paired_measures
from hill_explicit_supplier_role_options import CatalogRoles
from hill_model import assert_inputs, bounded_stop, conversation
from hill_teacher_archive_replay import current_menu, replay_classifier
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import AssortmentFields
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.supplied_fields import sold_item_projection
from teacher import FOLDER, PROGRESS, update_current

from runtime.ingest import Product
from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS


def compare_pair(original, candidate, supported_path):
    if not supported_path or candidate["prediction"] != supported_path:
        return original
    return candidate


def score_key(classifier, case, menu):
    if not menu:
        return None
    locale = case["language"]
    if locale == "und" and classifier.choice_locale and classifier.choice_locale.match(case["evidence"]) == classifier.typed_locale:
        locale = classifier.typed_locale
    recipe = classifier.recipe
    messages = conversation({**case, "language": locale}, menu, classifier.instructions, Product, classifier.catalog,
                            unknown_choice_locales=recipe["catalog_option_aliases_for_unknown_language"])
    return reference_key(classifier.base_reference["revision"], recipe["checkpoint"]["files"], messages, menu,
                         recipe["rank_margins"])


def cached_scores(cohort):
    cache = {}
    for descriptor in cohort.get("reference_scores", ()):
        for row in rows(descriptor):
            if row["id"] in cache:
                raise ValueError(f"Duplicate cached reference for {row['id']}")
            cache[row["id"]] = row
    return cache


def measure(classifier, case, cached, assortment, roles):
    menu = current_menu(classifier, case)
    cached = cached.get(case["id"])
    if cached is not None and any(cached[key] != value for key, value in (
        ("group", case["group"]), ("expected", case["expected"]), ("menu", menu),
        ("language", case["language"]), ("format", case["format"]),
        ("reference_key", score_key(classifier, case, menu)),
    )):
        raise ValueError(f"Cached score differs from the frozen case or current menu: {case['id']}")
    original = cached if cached is not None else classifier.measure({**case, "menu": menu})
    evidence = case["evidence"]
    cleaned, _, role, _ = sold_item_projection(evidence, assortment.names, assortment.descriptions)
    support = None
    candidate = original
    if role == "explicit supplied and excluded roles" and cleaned != evidence:
        support = assortment.match(evidence)
        if support is None:
            explicit = roles.inspect(evidence)
            if explicit.action == "explicit supplied variant":
                support = explicit.path
        changed = {**case, "evidence": cleaned}
        candidate = classifier.measure({**changed, "menu": current_menu(classifier, changed)})
    chosen = compare_pair(original, candidate, support)
    return {"id": case["id"], "role": role, "corroborated": support, "changed_input": candidate is not original,
            "reused_reference": cached is not None, "baseline": original, "projected": candidate,
            "corroborated_projection": chosen}


def summarize_pairs(pairs):
    arms = ("baseline", "projected", "corroborated_projection")
    scores = {arm: summarize(pair[arm] for pair in pairs) for arm in arms}
    changed = Counter()
    examples = []
    for row in pairs:
        before = row["baseline"]
        predicted = row["corroborated_projection"]["prediction"]
        changed["active projections"] += row["changed_input"]
        changed["reused reference scores"] += row["reused_reference"]
        changed["corroborated cases"] += bool(row["corroborated"])
        changed["model forwards"] += (not row["reused_reference"] and before["reference_key"] is not None)
        changed["model forwards"] += (row["changed_input"] and row["projected"]["reference_key"] is not None)
        if predicted != before["prediction"]:
            target = before["expected"]
            if target:
                change = "recovered exact" if target == predicted else (
                    "lost exact" if target == before["prediction"] else "changed other")
            else:
                change = "lost correct review" if predicted else "recovered review"
            changed[change] += 1
            if len(examples) < 18:
                examples.append({key: row[key] for key in ("id", "role", "corroborated")} | {
                    "historical_reference": before["expected"], "baseline": before["prediction"], "challenger": predicted,
                    "group": before["group"], "locale": before["fixture_language"],
                })
    return {"scores": scores, "changes": changed, "examples": examples,
            "metrics": {arm: paired_measures((row["baseline"], row[arm]) for row in pairs)
                        for arm in arms[1:]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    begun = monotonic()
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(begun, config, progress, reserve=33)
    reference = load_reference("cpu")
    _, recipe, catalog, _, locale, profile = reference
    if (catalog.version != config["catalog"] or recipe["checkpoint"] != config["adapter"]
            or recipe["rank_margins"] != config["rank_margins"] or locale != config["typed_choice_locale"]
            or profile is None or profile.identifier != config["confidence_profile"]):
        raise ValueError("The trial must pair against the locked preview")
    classifier, device, _ = replay_classifier(config, reference, "f16-metal")
    if classifier.base_reference != progress["model"]:
        raise ValueError("The trial loaded a different base revision")
    assortment = AssortmentFields(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    roles = CatalogRoles(catalog)
    collected = {}
    with ExitStack() as resources:
        classifier.warm()
        resources.callback(classifier.model.close)
        for name, cohort in config["cohorts"].items():
            cache = cached_scores(cohort)
            cases = rows(cohort["panel"])
            results = []
            for case in cases:
                if monotonic() >= stop:
                    break
                results.append(measure(classifier, case, cache, assortment, roles))
                if len(results) % 40 == 0:
                    update_current(phase=f"{name}: compared {len(results)} of {len(cases)} frozen inputs",
                                   device=device, hill_metrics={"paired cases in this cohort": len(results)})
            if results:
                output = FOLDER / f"{config['id']}-{name}.jsonl.gz"
                collected[name] = {**summarize_pairs(results), "paired": len(results), "target": len(cases),
                                   "trace": persist(output, results)}
    if not collected:
        raise TimeoutError("No matched supplied-item comparisons finished")
    path = FOLDER / f"{config['id']}.json"
    pairs = sum(cohort["paired"] for cohort in collected.values())
    forwards = sum(item["changes"]["model forwards"] for item in collected.values())
    seconds = monotonic() - begun
    write_json(path, {"catalog": catalog.version, "backend": device, "cohorts": collected,
                      "pairs": pairs, "new_model_forwards": forwards,
                      "pairs_per_minute": pairs * 60 / seconds, "seconds": seconds})
    update_current(phase=f"Compared explicit supplied-item evidence on {pairs} matched inputs", device=device,
                   hill_metrics={"paired cases": pairs, "pairs per minute": pairs * 60 / seconds},
                   scores={name: report["scores"] for name, report in collected.items()},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)})


if __name__ == "__main__":
    main()
