"""Freeze a catalog-validated Golden Synthetic legacy XML confirmation panel."""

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
from framework.datasets.registry import manifest as dataset_manifest, read_jsonl, validate_split_groups
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from golden_inputs import supplier_products
from legacy_article_options import focused_article_evidence
from long_trial import ROOT, TASK, page
from product_names import normalized_name


LANGUAGES = {"nl-NL", "en", "de", "fr"}


def authored_rows(source, catalog):
    leaves = {path.rsplit("/", 1)[1]: path for path in catalog.leaves}
    rows = []
    with source.open(encoding="utf-8", newline="") as stream:
        for index, case in enumerate(csv.DictReader(stream, delimiter="\t"), 1):
            leaf = case["leaf"]
            if (case["language"] not in LANGUAGES or not case["title"]
                    or leaf != "review" and leaf not in leaves or not case["segment"]):
                raise ValueError(f"Unexpected language, label or article in authored case {index}")
            attributes = {"Brand": "Fixture Workshop", "Type": f"SYN-{1630 + index}"}
            if case["specification"]:
                attributes["Specification"] = case["specification"]
            if value := case.get("property"):
                name, separator, text = value.partition("=")
                if not separator or not name or not text or name in attributes:
                    raise ValueError(f"Invalid optional property in authored case {index}")
                attributes[name] = text
            subject = {"name": case["title"], "description": case.get("description_override") or case["title"],
                       "attributes": attributes}
            signature = normalized_name(" | ".join((subject["name"], subject["description"],
                                                       attributes.get("Specification", ""))))
            rows.append({"id": f"SYN-LEGACY-CONFIRMATION-V1-{index:03}",
                         "group": f"legacy-confirmation-v1/{identifier(case['group'])}",
                         "segment": case["segment"], "language": case["language"], "format": "legacy-xml",
                         "label_status": "synthetic", "expected": leaves.get(leaf), "input": subject,
                         "evidence_key": sha256(signature.encode()).hexdigest(),
                         "source_profile": "teacher-authored-frozen-legacy-confirmation"})
    return rows


def separation(rows):
    data = TASK / "datasets"
    existing = [row for directory in (data / "syntheticdata", data / "checkdata/goldensynthetic", data / "checkdata/golden")
                for file in directory.glob("*.jsonl") for row in read_jsonl(file)]
    validate_split_groups({"existing": existing, "new_confirmation": rows},
                          lambda row: tuple(row[key] for key in ("id", "group", "evidence_key") if row.get(key)))
    if len(rows) != len({row["evidence_key"] for row in rows}):
        raise ValueError("The authored confirmation contains duplicate evidence")
    return len(existing)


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
    wall = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=8)
    current = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
               "metrics": {}, "device": "cpu", "synthetic_inventory": {}}

    def publish(phase):
        current.update(phase=phase, updated_at=now(),
                       peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{number:02}.json", current)
        page(report, session, current)

    publish("Verifying the authored examples, catalog, and standalone legacy parser")
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    sealed = verify(bundle)
    if digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]:
        raise ValueError("The selected release changed")
    catalog_source = bundle / sealed["catalog"]["path"]
    catalog = Catalog(catalog_source)
    source = (TASK / spec["authored"]["path"]).resolve()
    if not source.is_relative_to(TASK / "experiments/candidates") or digest(source) != spec["authored"]["sha256"]:
        raise ValueError("The authored source changed")
    rows = authored_rows(source, catalog)
    if len(rows) != spec["authored"]["records"] or catalog.version != spec["catalog_version"]:
        raise ValueError("The authored case inventory or catalog changed")
    compared = separation(rows)
    parse = reader(bundle, "legacy_confirmation_runtime")
    with TemporaryDirectory(dir=folder) as tmp:
        products = supplier_products(rows, Path(tmp), parse)
    scoped = Counter()
    for row in rows:
        product = products[row["id"]]
        if (product.language.split("-", 1)[0] != row["language"].split("-", 1)[0]
                or product.supplier_id != "SYNTHETIC-LEGACY-XML" or not product.location.startswith("product:")):
            raise ValueError("A fixture did not use the intended legacy parser or declared article locale")
        scoped[row["segment"]] += focused_article_evidence(product.evidence, "confirmed_article") is not None
    if monotonic() >= args.deadline - 8 or datetime.now(timezone.utc) >= wall:
        raise TimeoutError("The run ended before sealing the confirmation fixtures")
    path = folder / "legacy-scope-v1-confirmation.jsonl"
    with path.open("x", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    families = {row["expected"].rsplit("/", 1)[0] for row in rows if row["expected"]}
    receipt = {"records": len(rows), "positives": sum(row["expected"] is not None for row in rows),
               "groups": len({row["group"] for row in rows}), "families": len(families),
               "branches": len({family.split("/")[0] for family in families}),
               "languages": dict(Counter(row["language"] for row in rows)), "formats": {"legacy-xml": len(rows)},
               "verified_parsing": len(products), "existing_records_checked": compared,
               "scoped_records_by_segment": dict(scoped), "sha256": digest(path)}
    descriptor = path.with_suffix(".manifest.json")
    metadata = dataset_manifest(path, version="1.0.0", split="protected", origin="Teacher-authored original product evidence",
                                license_name="Project-authored fictional data", retrieval=f"datasets/checkdata/goldensynthetic/{path.name}",
                                created_at=spec["dataset_created_at"], experiment=spec["id"])
    write_json(descriptor, {**metadata, **receipt, "record_count": len(rows), "catalog_version": catalog.version,
                           "catalog_sha256": digest(catalog_source), "authored_source": spec["authored"],
                           "evaluation_split": "Golden Synthetic confirmation"})
    current["synthetic_inventory"]["confirmation"] = {
        **receipt, "path": path.relative_to(ROOT).as_posix(), "manifest_sha256": digest(descriptor),
    }
    current.update(status="measured", finished_at=now())
    publish("Saved the independent legacy XML examples and catalog validation")


if __name__ == "__main__":
    main()
