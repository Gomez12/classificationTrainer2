"""Measure candidate recall after suppressing reviewed repeated template fragments for retrieval."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from time import monotonic

from archive_trial import reader
from breadth_trial import load_panel
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from source_template_profile_trial import NUMBERED_NOTE, PHRASE_DELIMITER, SEARCHED_FIELDS, normal


def stripped_evidence(evidence, approved):
    parts = []
    changes = 0
    for field in evidence.split(" | "):
        name, marker, text = field.partition(": ")
        label = normal(name)
        if not marker or (label not in SEARCHED_FIELDS and not NUMBERED_NOTE.fullmatch(label)):
            parts.append(field)
            continue
        remaining = []
        for fragment in PHRASE_DELIMITER.split(text):
            key = sha256(f"{label}\0{normal(fragment)}".encode()).hexdigest()
            if key in approved:
                changes += 1
            else:
                remaining.append(fragment)
        if remaining:
            parts.append(f"{name}: {' '.join(remaining)}")
    return (" | ".join(parts), changes) if changes else (evidence, 0)


def paired_counts(values, expected, before, after):
    values["eligible"] += 1
    exact_before, exact_after = expected in before, expected in after
    values["reference_exact"] += exact_before
    values["challenger_exact"] += exact_after
    values["exact_gained"] += exact_after and not exact_before
    values["exact_lost"] += exact_before and not exact_after
    values["reference_top1"] += expected == before[0] if before else False
    values["challenger_top1"] += expected == after[0] if after else False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=float)
    options = parser.parse_args()
    spec = read_json(options.spec)
    folder, number = options.spec.parent, spec["round"]
    session = read_json(folder / "progress.json")
    settings = spec["evidence_template_retrieval"]
    selected = (TASK / settings["selection"]["path"]).resolve()
    if (not selected.is_relative_to(TASK / "experiments/candidates") or
            digest(selected) != settings["selection"]["sha256"]):
        raise ValueError("The reviewed fragment hashes differ from their sealed selection")
    selection = read_json(selected)
    profile = session["rounds"][selection["profile_round"] - 1]
    if profile["status"] != "measured" or not profile.get("teacher_review"):
        raise ValueError("The training-only source profile must be reviewed")
    private = profile["private_repeats"]
    path = (ROOT / private["path"]).resolve()
    if not path.is_relative_to(folder) or digest(path) != private["sha256"] or digest(path) != selection["private_sha256"]:
        raise ValueError("The approved fragments came from a different training-only profile")
    approved = {row["sha256"] for row in selection["approved"]}
    if not approved <= {row["phrase_sha256"] for row in read_jsonl(path)}:
        raise ValueError("A reviewed fragment is absent from the training-only profile")
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]:
        raise ValueError("The retrieval bundle differs from the sealed model")
    namespace = "source_template_retrieval"
    parse = reader(bundle, namespace)
    engine = import_module(f"{namespace}.classifier").Classifier(bundle, method="lexical-v2")
    engine.warm()
    records = import_module(f"{namespace}.machine_function_search")
    alternate = import_module(f"{namespace}.role_expansion_search")
    base = records.MachineFunctionSearch(engine.catalog, engine.search)
    role = alternate.RoleExpansionSearch(engine.catalog, engine.search, alternate.ROLE_REPLACEMENT_MODE)
    other = role.attach(records.MachineFunctionSearch(engine.catalog, engine.search))

    def paths(product):
        primary = [leaf for leaf, _ in base.retrieve_product(product, 8)]
        secondary = [leaf for leaf, _ in other.retrieve_product(product, 8)]
        return {"primary": primary, "role": secondary, "either": list(dict.fromkeys(primary + secondary))}

    counts = Counter()
    scope = defaultdict(lambda: defaultdict(Counter))
    groups, families = defaultdict(set), defaultdict(set)
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "metrics": {},
              "device": "cpu", "started_at": now(), "release_eligible": False}

    def publish(phase):
        result.update(updated_at=now(), phase=phase, source_template_retrieval={
            "counts": counts, "scores": scope,
            "groups": {key: len(value) for key, value in groups.items()},
            "catalog_families": {key: len(value) for key, value in families.items()},
        })
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    publish("Rebuilding the exact lexical and product-role candidate lists on frozen cohorts")
    tick = monotonic()
    seen_panels = set()
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for descriptor in settings["panels_from"]:
            prior = session["rounds"][descriptor["round"] - 1]
            file = TASK / "experiments/configs" / f"{spec['session']}-{descriptor['round']:02}.json"
            if digest(file) != descriptor["sha256"] or prior["status"] != "measured" or not prior.get("teacher_review"):
                raise ValueError("A matched evaluation panel changed")
            config = read_json(file)
            for panel, goal in config["panels"].items():
                native = bool(goal.get("native_review"))
                if descriptor.get("only_synthetic") and native:
                    continue
                if panel in seen_panels:
                    raise ValueError("A classification panel was repeated")
                seen_panels.add(panel)
                rows, products = load_panel(goal, config["sample_seed"], parse, engine, manifest, folder)
                cohort = "native" if native else "golden_synthetic"
                for row in rows:
                    if monotonic() >= options.deadline - 17:
                        result["status"] = "partial"
                        publish("Saved the completed, matched candidate lists")
                        return
                    product = products[row["id"]]
                    filtered, fragments = stripped_evidence(product.evidence, approved)
                    counts["articles"] += 1
                    counts["affected"] += bool(fragments)
                    counts["removed_fragments"] += fragments
                    groups[cohort].add(row["group"])
                    if expected := row["expected"]:
                        families[cohort].add(expected.rsplit("/", 1)[0])
                        before = paths(product)
                        after = paths(replace(product, evidence=filtered)) if fragments else before
                        counts["changed_rankings"] += before != after
                        for name in before:
                            paired_counts(scope[cohort][name], expected, before[name], after[name])
                        if fragments:
                            output.write(json.dumps({"suite": panel, "id": row["id"], "group": row["group"],
                                "expected": expected, "fragments": fragments, "reference": before,
                                "challenger": after}) + "\n")
                    if monotonic() - tick >= 15:
                        tick = monotonic()
                        output.flush()
                        publish(f"Checked {counts['articles']:,} articles and {counts['affected']:,} template matches")
    result.update(status="measured", finished_at=now())
    publish("Saved the template applicability and matched candidate recall measurements")


if __name__ == "__main__":
    main()
