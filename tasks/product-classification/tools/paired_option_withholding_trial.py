"""Audit counterfactual review targets where neither official choice is correct."""

import argparse
from collections import Counter, defaultdict
from importlib import import_module
import json
from pathlib import Path
from time import monotonic

from archive_trial import reader
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from paired_choice_curriculum_trial import reservations


def descriptions(catalog, leaf):
    return tuple(tuple(catalog.labels(leaf, tag)[1:]) for tag in ("nl-NL", "en"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=float)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    session = read_json(folder / "progress.json")
    controls = spec["paired_withholding"]
    prior = session["rounds"][controls["curriculum_round"] - 1]
    previous = prior["data"]
    source = (ROOT / previous["path"]).resolve()
    if (prior["status"] != "measured" or not prior.get("teacher_review")
            or previous["sha256"] != controls["curriculum_sha256"] or digest(source) != previous["sha256"]
            or not source.is_relative_to(folder.resolve())):
        raise ValueError("The retained preference training inventory changed")
    descriptor = controls["candidate"]
    bundle = (ROOT / descriptor["path"]).resolve()
    if (not bundle.is_relative_to(ROOT / ".artifacts/releases/product-classification")
            or digest(bundle / "manifest.json") != descriptor["manifest_sha256"]):
        raise ValueError("The supported candidate differs from the measured comparison")
    manifest = verify(bundle)
    if previous["catalog_sha256"] != manifest["catalog"]["sha256"]:
        raise ValueError("The catalog used to derive comparison pairs changed")
    namespace = "paired_withholding_runtime"
    reader(bundle, namespace)
    classifier = import_module(f"{namespace}.classifier").Classifier(bundle, method="lexical-v2")
    product_type = import_module(f"{namespace}.ingest").Product
    machine = import_module(f"{namespace}.machine_function_search").MachineFunctionSearch
    role = import_module(f"{namespace}.role_expansion_search")
    classifier.warm()
    original = machine(classifier.catalog, classifier.search)
    alternative = role.RoleExpansionSearch(
        classifier.catalog, classifier.search, role.ROLE_REPLACEMENT_MODE).attach(machine(classifier.catalog, classifier.search))
    held_families, held_keys = reservations()
    rows = read_jsonl(source)
    if len(rows) != previous["records"] or len({row["group"] for row in rows}) != len(rows):
        raise ValueError("The underlying training groups are incomplete or repeated")
    counts = Counter()
    origins, locales = defaultdict(Counter), defaultdict(Counter)
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "metrics": {},
              "started_at": now(), "device": "cpu", "release_eligible": False}
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"

    def publish(phase):
        result.update(phase=phase, updated_at=now(), paired_withholding={
            "counts": counts, "origins": origins, "languages": locales})
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    publish("Finding realistic alternate choices after removing the exact leaf")
    checkpoint = monotonic()
    derived = []
    for row in rows:
        if monotonic() >= args.deadline - 14:
            result["status"] = "partial"
            break
        counts["groups"] += 1
        if held_keys.intersection((row["group"], row["sha256_evidence"], row["source_evidence_key"])):
            raise ValueError("A training group is in the new protected corpus")
        observation = dict(row)
        if expected := row["expected"]:
            counts["positives"] += 1
            if expected.rsplit("/", 1)[0] in held_families:
                raise ValueError("The curriculum now overlaps a protected evaluation family")
            rival = row["options"][0]
            product = product_type("reviewed-training-evidence", f"group:{row['group']}", row["id"], None,
                                   row["evidence"], row["language"])
            ordinary_candidates = original.retrieve_product(product, 8)
            role_candidates = alternative.retrieve_product(product, 8)
            combined = list(dict.fromkeys([*dict(ordinary_candidates), *dict(role_candidates)]))
            excluded_labels = {descriptions(classifier.catalog, node) for node in (expected, rival)}
            third = next((leaf for leaf in combined
                          if leaf not in (expected, rival) and leaf.rsplit("/", 1)[0] not in held_families
                          and descriptions(classifier.catalog, leaf) not in excluded_labels), None)
            if third:
                observation["withheld_options"] = [rival, third]
                counts["review_contrasts"] += 1
                origins[row["origin"]]["review_contrasts"] += 1
                locales[row["language"]]["review_contrasts"] += 1
                counts["third_in_same_expected_family"] += third.rsplit("/", 1)[0] == expected.rsplit("/", 1)[0]
            else:
                counts["without_distinct_counterfactual"] += 1
        else:
            counts["explicit_review_groups"] += 1
        derived.append(observation)
        if monotonic() - checkpoint >= 15:
            checkpoint = monotonic()
            publish(f"Audited {counts['review_contrasts']} distinct category-withholding controls")
    target = folder / f"paired-choice-withholding-{number:02}.jsonl"
    with target.open("x", encoding="utf-8") as stream:
        for row in derived:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    result["data"] = {**previous, "path": target.relative_to(ROOT).as_posix(), "sha256": digest(target),
                      "records": len(derived), "parent_sha256": previous["sha256"],
                      "review_contrasts": counts["review_contrasts"], "split": "train"}
    if result["status"] != "partial":
        result.update(status="measured", finished_at=now())
        publish("Saved supported groups with verified category-withholding alternatives")
    else:
        publish("Saved a partial inventory for Teacher review")


if __name__ == "__main__":
    main()
