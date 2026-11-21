"""Freeze independently authored product-role and adjacent-scope confirmation fixtures."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from archive_trial import reader
from catalog_breadth_data import Catalog
from framework.datasets.registry import manifest as dataset_manifest
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from golden_inputs import supplier_products
from legacy_confirmation_trial import separation
from long_trial import TASK, page
from product_names import normalized_name


def authored_cases(catalog, source, dataset):
    leaves = {leaf.rsplit("/", 1)[1]: leaf for leaf in catalog.leaves}
    rows = []
    with source.open(encoding="utf-8", newline="") as stream:
        for index, (label, language, form, group, title, body, encoded, rationale) in enumerate(
                csv.reader(stream, delimiter="\t"), 1):
            if label != "review" and label not in leaves:
                raise ValueError(f"Unknown exact role leaf at row {index}")
            if language not in {"nl", "en", "fr", "de"} or form not in {"json", "xml", "zip", "xlsx"}:
                raise ValueError(f"Unknown fixture locale or parser at row {index}")
            attributes = json.loads(encoded)
            if not isinstance(attributes, dict) or not all(isinstance(value, str) for value in attributes.values()):
                raise ValueError(f"Expected localized text dimensions at row {index}")
            leaf = leaves.get(label)
            key = sha256(normalized_name(title + "\n" + body + "\n" + encoded).encode()).hexdigest()
            identity = f"SYN-{dataset.upper()}-{index:03}"
            rows.append({"id": identity, "group": f"{dataset}/{identifier(group)}", "language": language,
                         "format": form, "expected": leaf, "rationale": rationale, "evidence_key": key,
                         "catalog_family": leaf.rsplit("/", 1)[0] if leaf else None,
                         "segment": catalog.nodes[leaf.split("/")[0]]["nl-NL"] if leaf else "Insufficient evidence",
                         "source_profile": "independent-role-confirmation", "label_status": "teacher_verified_synthetic",
                         "input": {"name": title, "description": body, "attributes": attributes}})
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--spec", type=Path, required=True)
    cli.add_argument("--model-dir", type=Path, required=True)
    cli.add_argument("--deadline", type=float, required=True)
    args = cli.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    archive = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running",
              "started_at": now(), "device": "cpu", "synthetic_inventory": {}, "metrics": {}}

    def publish(phase):
        result.update(phase=phase, updated_at=now(), peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss
                      * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{number:02}.json", result)
        page(report, archive, result)

    publish("Checking catalog labels and independent fictional evidence")
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]:
        raise ValueError("The source parser must be verified")
    catalog = Catalog(bundle / manifest["catalog"]["path"])
    source = (TASK / spec["authored"]["path"]).resolve()
    if not source.is_relative_to(TASK / "experiments/candidates") or digest(source) != spec["authored"]["sha256"]:
        raise ValueError("The authored role reference differs from the registered source")
    dataset = identifier(spec["dataset_id"])
    cases = authored_cases(catalog, source, dataset)
    earlier = separation(cases)
    with TemporaryDirectory(dir=folder) as scratch:
        products = supplier_products(cases, Path(scratch), reader(bundle, "role_fixture_runtime"))
    wall = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=6)
    if monotonic() >= args.deadline - 6 or datetime.now(timezone.utc) >= wall:
        raise TimeoutError("The bounded independent fixture audit expired")
    destination = folder / f"{dataset}.jsonl"
    with destination.open("x", encoding="utf-8") as handle:
        for row in cases:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = {"records": len(cases), "verified_parsing": len(products), "previous_records_checked": earlier,
              "groups": len({row["group"] for row in cases}), "eligible": sum(row["expected"] is not None for row in cases),
              "branches": len({row["expected"].split("/")[0] for row in cases if row["expected"]}),
              "locales": dict(Counter(row["language"] for row in cases)),
              "formats": dict(Counter(row["format"] for row in cases))}
    receipt = destination.with_suffix(".manifest.json")
    write_json(receipt, {**dataset_manifest(destination, version="1.0.0", split="protected",
                origin="Independent fictional supplied-role boundaries", license_name="Project-authored test data",
                retrieval=f"datasets/checkdata/goldensynthetic/{destination.name}",
                created_at=spec["dataset_created_at"], experiment=spec["id"]),
                **counts, "evaluation_split": "Golden Synthetic confirmation", "catalog_version": catalog.version,
                "catalog_sha256": manifest["catalog"]["sha256"], "authored_source": spec["authored"]})
    result["synthetic_inventory"]["confirmation"] = {**counts, "path": str(destination.relative_to(ROOT)),
        "sha256": digest(destination), "manifest_sha256": digest(receipt)}
    result.update(status="measured", finished_at=now())
    publish("Saved the independently verified confirmation split")


if __name__ == "__main__":
    main()
