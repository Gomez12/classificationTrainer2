"""Assemble disjoint A/B/X supervision in the deployed product comparison format."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import monotonic

from archive_trial import reader
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from golden_inputs import supplier_products
from long_trial import TASK, page
from native_review import registered_native_annotations
from reviewed_training_mix import reviewed_row
from shortlisted_training_trial import referenced_families, row_keys
from source_shaped_curriculum_trial import evaluation_families


def checked_source(spec):
    manifest = TASK / spec["path"]
    if digest(manifest) != spec["sha256"]:
        raise ValueError("The source supervision manifest has changed")
    meta = read_json(manifest)
    if meta["split"] != "train":
        raise ValueError("Select a registered training split")
    location = (ROOT / meta["local_path"]).resolve() if meta.get("local_path") else manifest.with_name(
        manifest.name.replace(".manifest.json", ".jsonl"))
    if not location.is_relative_to(ROOT / ".artifacts") or digest(location) != meta["sha256"]:
        raise ValueError("The reviewed local training corpus is unavailable or different")
    rows = read_jsonl(location)
    if len(rows) != meta["records"] or any(row["label_status"] != "synthetic" and not reviewed_row(row) for row in rows):
        raise ValueError("A training example has unregistered provenance")
    return meta, rows


def reservations():
    annotated = list(registered_native_annotations(TASK))
    source_keys = {value for row in annotated for name in ("group_sha256", "evidence_sha256", "evaluation_group")
                   if (value := row.get(name))}
    documented = [row for file in (TASK / "datasets/checkdata").rglob("*.jsonl") if "replay" not in file.stem
                  for row in read_jsonl(file)]
    return evaluation_families(), source_keys | {key for row in documented for key in row_keys(row)}


def options(product, expected, original, alternative, excluded, catalog):
    first = [leaf for leaf, _ in original.retrieve_product(product, 8)]
    role = [leaf for leaf, _ in alternative.retrieve_product(product, 8)]
    available = list(dict.fromkeys([*first[:1], *role[:1], *first[1:], *role[1:]]))
    if expected and expected not in available:
        return None
    safe = [leaf for leaf in available if leaf.rsplit("/", 1)[0] not in excluded and leaf != expected]
    if not safe:
        return None

    def language_labels(leaf):
        return tuple(tuple(catalog.labels(leaf, tag)[1:]) for tag in ("nl-NL", "en"))

    if expected:
        different = next((leaf for leaf in safe if language_labels(leaf) != language_labels(expected)), None)
        return (different, expected) if different else None
    left = safe[0]
    right = next((leaf for leaf in safe[1:] if language_labels(leaf) != language_labels(left)), None)
    return (left, right) if right else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=float)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    progress = read_json(folder / "progress.json")
    controls = spec["paired_curriculum"]
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]:
        raise ValueError("The comparator uses a different catalog and source parser")
    package = "paired_curriculum_runtime"
    parse = reader(bundle, package)
    runtime = import_module(f"{package}.classifier")
    product_type = import_module(f"{package}.ingest").Product
    machine = import_module(f"{package}.machine_function_search").MachineFunctionSearch
    role = import_module(f"{package}.role_expansion_search")
    classifier = runtime.Classifier(bundle, method="lexical-v2")
    classifier.warm()
    original = machine(classifier.catalog, classifier.search)
    alternative = role.RoleExpansionSearch(
        classifier.catalog, classifier.search, role.ROLE_REPLACEMENT_MODE).attach(machine(classifier.catalog, classifier.search))
    training_manifest, supplied = checked_source(controls["source"])
    protected_families, protected_keys = reservations()
    counts = Counter()
    by_language = defaultdict(Counter)
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "metrics": {},
              "started_at": now(), "device": "cpu", "release_eligible": False}
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"

    def publish(phase):
        result.update(phase=phase, updated_at=now(), paired_curriculum={"counts": counts, "languages": by_language})
        write_json(folder / f"result-{number:02}.json", result)
        page(report, progress, result)

    publish("Validating separate evaluation groups and constructing two-choice targets")
    eligible = []
    for row in supplied:
        if referenced_families(row) & protected_families or protected_keys.intersection(row_keys(row)):
            counts["excluded_evaluation"] += 1
        else:
            eligible.append(row)
    counts["enumerated"] = len(supplied)
    if len({row["id"] for row in eligible}) != len(eligible):
        raise ValueError("The source curriculum repeats training identifiers")
    with TemporaryDirectory(dir=folder) as fixtures:
        normalized = supplier_products([row for row in eligible if row["label_status"] == "synthetic"], Path(fixtures), parse)
    random = Random(spec["sample_seed"])
    random.shuffle(eligible)
    encountered, families, branches = set(), set(), set()
    rows = []
    last = monotonic()
    for row in eligible:
        if monotonic() >= args.deadline - 15:
            result["status"] = "partial"
            break
        native = reviewed_row(row)
        product = (product_type(row["source"], f"group:{row['group']}", row["group"], None,
                                row["model_evidence"], row["language"]) if native else normalized[row["id"]])
        counts["processed"] += 1
        expected = row["expected"]
        evidence_hash = sha256(product.evidence.encode()).hexdigest()
        trace_keys = set(row_keys(row)) | {evidence_hash}
        if encountered & trace_keys or protected_keys & trace_keys:
            counts["repeated_or_reserved_evidence"] += 1
            continue
        if product.reason or not product.evidence:
            counts["invalid_source_evidence"] += 1
            continue
        if expected and (expected.count("/") != 3 or expected not in classifier.catalog.nodes):
            raise ValueError("An exact training label does not refer to a level-four catalog node")
        chosen = options(product, expected, original, alternative, protected_families, classifier.catalog)
        if not chosen:
            counts["no_eligible_rival"] += 1
            continue
        target = "B" if expected else "X"
        counts["included"] += 1
        counts["native" if native else "synthetic"] += 1
        counts["supported" if expected else "review"] += 1
        by_language[row["language"]][target] += 1
        encountered.update(trace_keys)
        families.update(referenced_families(row))
        if expected:
            branches.add(expected.split("/", 1)[0])
        rows.append({"id": row["id"], "evidence": product.evidence, "language": row["language"],
                     "sha256_evidence": evidence_hash, "source_evidence_key": row["evidence_key"], "group": row["group"],
                     "origin": "native_provisional_training" if native else "catalog_grounded_synthetic",
                     "expected": expected, "options": chosen, "target": target,
                     "evidence_case": row.get("evidence_case", "reviewed_source")})
        if monotonic() - last >= 15:
            last = monotonic()
            publish(f"Validated {counts['included']} distinct comparison groups")
    path = folder / f"paired-choice-curriculum-{number:02}.jsonl"
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    result["data"] = {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path), "storage": "private_local",
                      "records": len(rows), "families": len(families), "branches": len(branches),
                      "source": controls["source"], "source_sha256": training_manifest["sha256"],
                      "catalog_version": manifest["catalog"]["version"], "catalog_sha256": manifest["catalog"]["sha256"],
                      "split": "train"}
    if result["status"] == "running":
        result.update(status="measured", finished_at=now())
        publish("Published the audited grouped A/B/X training inventory")
    else:
        publish("Saved the partial training inventory for Teacher review")


if __name__ == "__main__":
    main()
