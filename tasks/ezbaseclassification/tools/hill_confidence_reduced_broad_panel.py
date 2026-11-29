"""Freeze matched protected cases with the explicit assortment fields removed."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import monotonic

from breadth_datasets import LOCALES, order
from breadth_retrieval import WeightedIndex
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from hill_sold_caption_coverage import SoldCaption, reduce_evidence
from tasks.ezbaseclassification.deliverables.Cliscript.classify import (
    DESCRIPTION_FIELDS, TITLE_FIELDS, load_reference, terms,
)
from teacher import FOLDER, update_current

from runtime.retrieval import ProductSearch, evidence_terms
from runtime.role_retrieval import RoleRetrieval, product_fields


def select(config, catalog):
    caption = SoldCaption(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    choices = defaultdict(list)
    for row in rows(config["panel"]):
        before = row["evidence"]
        evidence = reduce_evidence(before)
        if row["expected"] and evidence != before and caption.proposed(evidence, False)[0] == row["expected"]:
            choices[row["fixture_language"]].append((row, evidence))
    selected = []
    formats, departments = Counter(), Counter()
    if set(choices) != set(LOCALES) or any(len(pairs) < config["per_language"] for pairs in choices.values()):
        raise ValueError("There are too few independently resolvable reduced product captions")
    for language, options in sorted(choices.items()):
        def balance(pair):
            row, _ = pair
            return (formats[language, row["format"]], departments[row["group"].split("/", 1)[0]],
                    order(config["seed"], row["id"]))

        for _ in range(config["per_language"]):
            row, evidence = min(options, key=balance)
            options.remove((row, evidence))
            formats[language, row["format"]] += 1
            departments[row["group"].split("/", 1)[0]] += 1
            selected.append((row, evidence))
    return selected


def prepare(config, catalog, output):
    index, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    result = []
    for row, evidence in select(config, catalog):
        reduced = {**row, "id": f"{row['id']}-without-assortment", "original_case_id": row["id"],
                   "product_id": row.get("product_id", row["id"]),
                   "evidence": evidence, "scope_evidence": "literal sold caption without assortment"}
        views = menu_views(index, reduced, terms, evidence_terms)
        reduced["menu"] = candidate_menus(reduced, views, lexical, roles, product_fields)["fused_eight"]
        result.append(reduced)
    return {"input_panel": config["panel"], "panel": persist(output.with_suffix(".jsonl.gz"), result),
            "groups": len({row["group"] for row in result}),
            "exact_offered": sum(row["expected"] in row["menu"] for row in result),
            "languages": Counter(row["fixture_language"] for row in result),
            "formats": Counter(row["format"] for row in result), "training_eligible": False}


def compare(config, catalog):
    original, reduced = (read_json(ROOT / config[arm]) for arm in ("original_scores", "reduced_scores"))
    if (original["catalog"] != catalog.version or reduced["catalog"] != catalog.version
            or original["confidence_profile"] != reduced["confidence_profile"]):
        raise ValueError("Both text views must use the same verified catalog and confidence profile")
    before = {row["id"]: row for row in rows(original["accepted"])}
    after = {row["id"]: row for row in rows(reduced["accepted"])}
    pairs = rows(reduced["panel"])
    if after.keys() != {row["id"] for row in pairs}:
        raise ValueError("The reduced text scores did not preserve all frozen source views")
    counts, transitions = Counter(), Counter()
    changes, same_choice = [], []
    for item in pairs:
        left, right = before[item["original_case_id"]], after[item["id"]]
        if any(item[key] != left[key] or item[key] != right[key] for key in ("expected", "group", "language", "format")):
            raise ValueError("A reduced record belongs to a different original fixture")
        path = item["expected"]
        results = ["exact" if row["prediction"] == path else "wrong" if row["prediction"] else "review"
                   for row in (left, right)]
        counts.update({"pairs": 1, "original_offered": path in left["menu"], "reduced_offered": path in right["menu"],
                       "original_exact": results[0] == "exact", "reduced_exact": results[1] == "exact",
                       "original_wrong": results[0] == "wrong", "reduced_wrong": results[1] == "wrong"})
        transitions[f"{results[0]} to {results[1]}"] += 1
        if left["prediction"] == right["prediction"]:
            if left["prediction"]:
                same_choice.append(abs(left["confidence"] - right["confidence"]))
        else:
            changes.append({"id": item["id"], "expected": path, "original": left, "reduced": right})
    return {"profile": original["confidence_profile"], "groups": counts["pairs"], "counts": counts,
            "transitions": transitions, "same_path_confidence_changes": {"cases": len(same_choice),
               "median_absolute": median(same_choice) if same_choice else None,
               "maximum_absolute": max(same_choice, default=None)}, "changed_paths": changes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    catalog = load_reference("cpu")[2]
    output = FOLDER / f"{config['id']}.json"
    if config["operation"] == "prepare":
        report = prepare(config, catalog, output)
        phase = "Froze protected product texts without their explicit assortment fields"
    elif config["operation"] == "compare":
        report = compare(config, catalog)
        phase = "Compared actual decisions with and without the explicit assortment fields"
    else:
        raise ValueError("Unknown protected product evidence operation")
    write_json(output, {"catalog": catalog.version, **report, "new_model_forwards": 0,
                        "seconds": monotonic() - started})
    update_current(phase=phase, hill_metrics={"paired catalog families": report["groups"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
