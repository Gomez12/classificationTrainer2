"""Select supported and hard unsupported pairs from registered synthetic training articles."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from random import Random
from resource import RUSAGE_SELF, getrusage
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from archive_trial import reader
from framework.datasets.registry import read_jsonl, validate_split_groups
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from golden_inputs import supplier_products
from long_trial import ROOT, TASK, page
from native_review import registered_native_annotations
from role_retrieval import words


SYNTHETIC = TASK / "datasets/syntheticdata"
NAME = "candidate-entailment-v1-train"


def family(path):
    return path.rsplit("/", 1)[0] if path else None


def identity(row):
    return (row.get("group"), row.get("evidence_key"), row.get("catalog_family"), family(row.get("expected")),
            *row.get("catalog_families", ()))


def training_fixture(row):
    if "format" in row:
        return row
    fields = row["input"]
    if fields["ProductId"] != row["id"] or fields["Language"] != row["language"]:
        raise ValueError("Legacy fictional article identity or language differs from the manifest")
    return {**row, "format": "json", "evidence_case": "legacy_authored_article",
            "input": {**fields, "name": fields["Name"], "description": fields["Description"], "attributes": {}}}


def collect_sources(sources):
    rows = {}
    for source in sources:
        name = source["file"]
        if Path(name).name != name or not name.endswith(".jsonl"):
            raise ValueError("Invalid training source path")
        path = SYNTHETIC / name
        metadata = read_json(path.with_suffix(".manifest.json"))
        if metadata["split"] != "train" or metadata["sha256"] != source["sha256"] or digest(path) != source["sha256"]:
            raise ValueError("Source is outside the registered synthetic train split")
        for row in read_jsonl(path):
            if row["label_status"] != "synthetic":
                raise ValueError("Only previously registered fictional evidence can enter this curriculum")
            rows.setdefault(row["evidence_key"], training_fixture(row))
    evaluation = [row for part in (TASK / "datasets/checkdata/goldensynthetic", TASK / "datasets/checkdata/golden")
                  for path in sorted(part.glob("*.jsonl")) for row in read_jsonl(path)]
    native = list(registered_native_annotations(TASK))
    protected = {key for row in evaluation + native for key in identity(row) if key}
    omitted = {row["group"] for row in rows.values() if protected.intersection(identity(row))}
    kept = [row for row in rows.values() if row["group"] not in omitted]
    validate_split_groups({"train": kept, "held_out": evaluation + native},
                          lambda row: tuple(key for key in identity(row) if key))
    if len({row["id"] for row in kept}) != len(kept):
        raise ValueError("Training articles from the source packs share an ID")
    return kept, {"excluded_groups": len(omitted), "excluded_records": len(rows) - len(kept)}


def distances(catalog, leaf):
    return {tuple(words(text)) for text in catalog.nodes[leaf].values()}


def hard_candidate(search, catalog, product, target, known):
    matches = search.retrieve(product.evidence, 12, product.language)
    candidates = [leaf for leaf, _ in matches if leaf != target and leaf in known
                  and (target is None or distances(catalog, target).isdisjoint(distances(catalog, leaf)))]
    if target:
        same_role = [leaf for leaf in candidates if family(leaf) == family(target)]
        if same_role:
            return same_role[0], "sibling"
    return (candidates[0], "nearest_other_role" if target else "unsupported_article") if candidates else (None, None)


def hard_family_candidate(search, catalog, product, target, known_families):
    expected_family = family(target)
    if expected_family is None:
        return None
    label = distances(catalog, expected_family)
    for path, _ in search.retrieve(product.evidence, 160, product.language):
        alternative = family(path)
        if alternative in known_families and alternative != expected_family and (
                label.isdisjoint(distances(catalog, alternative))):
            return path
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=float)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    session = read_json(folder / "progress.json")
    number = spec["round"]
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running",
              "started_at": now(), "metrics": {}, "device": "cpu"}
    wall = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=15)

    def checkpoint(phase):
        rss = getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        result.update(phase=phase, updated_at=now(), peak_process_rss_bytes=rss)
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    checkpoint("Checking synthetic provenance and excluding all registered held-out families")
    rows, excluded = collect_sources(spec["training_sources"])
    Random(spec["sample_seed"]).shuffle(rows)
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    parse = reader(bundle, "entailment_examples_runtime")
    runtime = import_module("entailment_examples_runtime.classifier")
    classifier = runtime.Classifier(bundle)
    search = runtime.ProductSearch(classifier.catalog)
    leaves = set(classifier.catalog.leaves)
    unit = spec.get("contrast_unit", "leaf")
    if unit not in {"leaf", "family"}:
        raise ValueError("Choose leaf or family catalog contrasts")
    if unit == "family":
        known_families = {family(row["expected"]) for row in rows if row["expected"]}
    pairs, counts = [], Counter()
    with TemporaryDirectory(dir=folder) as temp:
        products = supplier_products(rows, Path(temp), parse)
        for index, row in enumerate(rows, 1):
            if monotonic() >= args.deadline - 15 or datetime.now(timezone.utc) >= wall:
                break
            target = row["expected"]
            product = products[row["id"]]
            if (target and target not in leaves) or product.reason or product.product_id != row["id"]:
                raise ValueError("A training sample or target differs from the sealed parser and catalog")
            choices = [(target, "exact")] if target else []
            if unit == "family":
                negative = hard_family_candidate(search, classifier.catalog, product, target, known_families)
                if not negative:
                    continue
                reason = "plausible_other_family"
            else:
                negative, reason = hard_candidate(search, classifier.catalog, product, target, leaves)
            if negative:
                choices.append((negative, reason))
            for candidate, contrast in choices:
                pair_id = sha256(f"{row['evidence_key']}:{candidate}".encode("utf-8")).hexdigest()
                pairs.append({**row, "pair_id": pair_id, "candidate": candidate,
                              "supported": candidate == target, "contrast": contrast,
                              "model_evidence": product.evidence, "parsed_language": product.language})
                counts[contrast] += 1
            if index % 200 == 0:
                checkpoint(f"Checked labels and parsed {index:,} of {len(rows):,} fictional training articles")
        else:
            index = len(rows)
    if not (pairs and counts["exact"] and counts.total() > counts["exact"]):
        raise ValueError("The curriculum requires both exact and unsupported examples")
    directory = folder / f"entailment-corpus-{number:02}"
    directory.mkdir(exist_ok=False)
    name = identifier(spec.get("dataset_id", NAME))
    path = directory / f"{name}.jsonl"
    with path.open("x", encoding="utf-8") as stream:
        for pair in pairs:
            stream.write(json.dumps(pair, ensure_ascii=False) + "\n")
    catalog_families = {family(row["expected"]) for row in pairs if row["expected"]}
    metadata = {
        "id": name, "version": "1.0.0", "split": "train", "sha256": digest(path),
        "catalog_version": classifier.catalog.version, "catalog_sha256": manifest["catalog"]["sha256"],
        "sources": spec["training_sources"], "seed": spec["sample_seed"], "generator_sha256": digest(Path(__file__)),
        "pairs": len(pairs), "records": len({row["id"] for row in pairs}), "families": len(catalog_families),
        "groups": len({row["group"] for row in pairs}), "roles": dict(counts), "exclusions": excluded,
        "languages": dict(Counter(row["language"] for row in pairs)),
        "formats": dict(Counter(row["format"] for row in pairs)),
        "source_profiles": dict(Counter(row["source_profile"] for row in pairs)),
        **({"contrast_unit": "family"} if unit == "family" else {}),
    }
    write_json(path.with_suffix(".manifest.json"), metadata)
    result.update(status="measured" if index == len(rows) else "partial", finished_at=now(),
                  curriculum={**metadata, "path": path.relative_to(ROOT).as_posix()})
    checkpoint("Saved the supported and unsupported synthetic pairs for Teacher review")


if __name__ == "__main__":
    main()
