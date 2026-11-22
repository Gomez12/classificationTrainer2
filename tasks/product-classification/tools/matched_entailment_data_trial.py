"""Publish disjoint support, rejection and missing-evidence examples."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from archive_trial import reader
from catalog_breadth_data import Catalog
from entailment_data_trial import collect_sources, identity
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from golden_inputs import supplier_products
from long_trial import TASK, page
from native_review import registered_native_annotations
from role_contrast_audit_trial import paired_roles


def matched_rows(rows):
    articles = defaultdict(list)
    for row in rows:
        articles[row["evidence_key"]].append(row)
    for observations in articles.values():
        if not observations[0]["expected"]:
            yield from observations[:1]
            continue
        positive = next((row for row in observations if row["supported"]), None)
        negative = next((row for row in observations if row["contrast"] == "sibling"), None)
        if negative is None:
            negative = next((row for row in observations if not row["supported"]), None)
        if positive and negative:
            yield positive
            yield negative


def support_fixture(row, product, candidate, contrast):
    if product.reason or not product.evidence or product.product_id != row["id"]:
        raise ValueError("The sealed parser changed a training product identity")
    pair_id = sha256(f"{row['evidence_key']}:{candidate}".encode()).hexdigest()
    return {**row, "pair_id": pair_id, "candidate": candidate, "contrast": contrast,
            "supported": candidate == row["expected"], "model_evidence": product.evidence,
            "parsed_language": product.language}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    session = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    controls = spec["matched_corpus"]
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running",
              "started_at": now(), "metrics": {}, "device": "cpu"}

    def publish(phase):
        result.update(phase=phase, updated_at=now())
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    publish("Rechecking training exclusions against the expanded data")
    train = TASK / "datasets/syntheticdata"
    original = controls["audited_support"]
    source = train / (identifier(original["id"]) + ".jsonl")
    metadata = read_json(source.with_suffix(".manifest.json"))
    if metadata["split"] != "train" or digest(source) != original["sha256"] or metadata["sha256"] != original["sha256"]:
        raise ValueError("Expected the registered audited support set")
    eval_rows = [row for path in (TASK / "datasets/checkdata").rglob("*.jsonl")
                 if "replay" not in path.stem for row in read_jsonl(path)]
    eval_rows.extend(registered_native_annotations(TASK))
    blocked = {key for row in eval_rows for key in identity(row) if key}
    base = read_jsonl(source)
    omitted = {row["group"] for row in base if blocked.intersection(identity(row))}
    selected = list(matched_rows(row for row in base if row["group"] not in omitted))
    role_source = controls["role_reversals"]
    role_rows, role_exclusions = collect_sources([role_source])
    reverse_groups = list(paired_roles(role_rows))
    candidates_by_group = {left["group"]: sorted((left["expected"], right["expected"]))
                           for left, right, _ in reverse_groups}

    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    if (digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]
            or metadata["catalog_sha256"] != manifest["catalog"]["sha256"]):
        raise ValueError("The catalog or sealed parser changed")
    parse = reader(bundle, "matched_entailment_data_runtime")
    catalog = Catalog(bundle / manifest["catalog"]["path"])
    products_seen = {row["evidence_key"] for row in selected}
    negatives, roles_added = 0, 0
    with TemporaryDirectory(dir=folder) as temp:
        products = supplier_products(role_rows, Path(temp), parse)
        for left, right, _ in reverse_groups:
            if monotonic() >= args.deadline - 15:
                raise TimeoutError("The matched curriculum could not be fully verified")
            if {left["evidence_key"], right["evidence_key"]} & products_seen:
                continue
            roles_added += 1
            for row, alternative in ((left, right), (right, left)):
                product = products[row["id"]]
                selected.append(support_fixture(row, product, row["expected"], "exact"))
                selected.append(support_fixture(row, product, alternative["expected"], "opposite_article_role"))
                products_seen.add(row["evidence_key"])
        for row in role_rows:
            if row["expected"] or row["evidence_key"] in products_seen:
                continue
            group_classes = candidates_by_group.get(row["group"])
            if group_classes:
                selected.append(support_fixture(row, products[row["id"]], group_classes[0], "unsupported_article"))
                negatives += 1
    leaf_ids = set(catalog.leaves)
    if (not selected or any(row["candidate"] not in leaf_ids or row["label_status"] != "synthetic"
                            or blocked.intersection(identity(row)) for row in selected)
            or len({row["pair_id"] for row in selected}) != len(selected)):
        raise ValueError("The matched curriculum failed its catalog or evaluation-exclusion audit")
    path = folder / (identifier(controls["output"]) + ".jsonl")
    with path.open("x", encoding="utf-8") as stream:
        for row in selected:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    inventory = {"id": path.stem, "version": "1.0.0", "split": "train", "path": path.relative_to(ROOT).as_posix(),
                 "sha256": digest(path), "catalog_version": catalog.version,
                 "catalog_sha256": manifest["catalog"]["sha256"], "pairs": len(selected),
                 "records": len({row["evidence_key"] for row in selected}),
                 "groups": len({row["group"] for row in selected}), "new_role_reversal_groups": roles_added,
                 "role_controls_added": negatives, "omitted_audited_groups": len(omitted),
                 "role_source_exclusions": role_exclusions, "parents": [original, role_source],
                 "families": len({row["expected"].rsplit("/", 1)[0] for row in selected if row["expected"]}),
                 "contrasts": dict(Counter(row["contrast"] for row in selected)),
                 "languages": dict(Counter(row["language"] for row in selected)),
                 "formats": dict(Counter(row["format"] for row in selected))}
    write_json(path.with_suffix(".manifest.json"), inventory)
    result.update(status="measured", curriculum=inventory, finished_at=now())
    publish("Saved group-matched support and rejection data")


if __name__ == "__main__":
    main()
