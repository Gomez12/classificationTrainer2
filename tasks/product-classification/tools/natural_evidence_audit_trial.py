"""Freeze new family-disjoint Golden Synthetic fixtures after independent parsing."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from archive_trial import reader
from catalog_article_role_data import excluded_families
from catalog_breadth_data import Catalog
from framework.datasets.registry import manifest as dataset_manifest
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from golden_inputs import supplier_products
from legacy_confirmation_trial import separation
from long_trial import ROOT, TASK, page
from natural_product_evidence_data import records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    settings = parser.parse_args()
    spec = read_json(settings.spec)
    folder, number = settings.spec.parent, spec["round"]
    session = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=8)
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running",
              "started_at": now(), "metrics": {}, "device": "cpu", "synthetic_inventory": {}}

    def publish(phase):
        scale = 1 if sys.platform == "darwin" else 1024
        result.update(phase=phase, updated_at=now(), peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * scale)
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    def check_deadline():
        if monotonic() >= settings.deadline - 8 or datetime.now(timezone.utc) >= wall:
            raise TimeoutError("The bounded run ended before verifying the fixtures")

    publish("Checking frozen authored examples and catalog family separation")
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    release = verify(bundle)
    if digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]:
        raise ValueError("The standalone parser bundle changed")
    catalog_path = bundle / release["catalog"]["path"]
    catalog = Catalog(catalog_path)
    if catalog.version != spec["catalog_version"]:
        raise ValueError("The catalog version changed")
    authored = (TASK / spec["authored"]["path"]).resolve()
    if not authored.is_relative_to(TASK / "experiments/candidates") or digest(authored) != spec["authored"]["sha256"]:
        raise ValueError("The authored scenarios changed")
    stem = identifier(spec["dataset_id"])
    excluded = sorted(excluded_families())
    splits = records(catalog, authored, excluded, f"SYN-{stem.upper()}",
                     controls_per_split=spec.get("controls_per_split", False))
    all_rows = [row for group in splits.values() for row in group]
    if sum(row["expected"] is not None for row in all_rows) != spec["authored"]["positive_count"]:
        raise ValueError("The number of catalog-validated positives differs")
    if spec.get("controls_per_split") and any(not any(row["expected"] is None for row in rows)
                                             for rows in splits.values()):
        raise ValueError("Each synthetic split must measure appropriate abstention")
    previous = separation(all_rows)
    rules = folder / f"{stem}-excluded-families.json"
    if rules.exists():
        raise FileExistsError(rules)
    write_json(rules, {"catalog_sha256": digest(catalog_path), "families": excluded})
    parse = reader(bundle, "independent_natural_fixture_runtime")
    with TemporaryDirectory(dir=folder) as temporary:
        products = supplier_products(all_rows, Path(temporary), parse)
    check_deadline()

    for split, rows in splits.items():
        languages = Counter()
        for row in rows:
            product = products[row["id"]]
            expected = row["language"].split("-", 1)[0]
            detected = product.language.split("-", 1)[0]
            if (row["format"] in {"xml", "json"} and expected != detected
                    or not product.source.split("!", 1)[0].endswith("." + row["format"])
                    or not product.location or not product.evidence):
                raise ValueError("The output lost its declared locale, parser route or source trace")
            languages.update([f"{row['format']}:{expected}->{detected}"])
        path = folder / f"{stem}-{split}.jsonl"
        with path.open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        receipt = {
            "records": len(rows), "record_count": len(rows),
            "positives": sum(row["expected"] is not None for row in rows),
            "groups": len({row["group"] for row in rows}),
            "families": len({row["catalog_family"] for row in rows}),
            "branches": len({row["catalog_family"].split("/")[0] for row in rows}),
            "branch_counts": dict(Counter(row["segment"] for row in rows if row["expected"])),
            "languages": dict(Counter(row["language"] for row in rows)),
            "formats": dict(Counter(row["format"] for row in rows)),
            "detected_locales_by_format": dict(languages), "verified_parsing": len(rows),
            "previous_records_checked": previous, "excluded_family_count": len(excluded),
        }
        metadata = dataset_manifest(path, version="1.0.0",
                                    split="protected" if split == "confirmation" else "development",
                                    origin="Independent Teacher-authored supplier-shaped product evidence",
                                    license_name="Project-authored fictional data",
                                    retrieval=f"datasets/checkdata/goldensynthetic/{path.name}",
                                    created_at=spec["dataset_created_at"], experiment=spec["id"])
        descriptor = path.with_suffix(".manifest.json")
        write_json(descriptor, {**metadata, **receipt, "evaluation_split": f"Golden Synthetic {split}",
                               "catalog_version": catalog.version, "catalog_sha256": digest(catalog_path),
                               "authored_source": spec["authored"], "exclusions_sha256": digest(rules),
                               "parser_manifest_sha256": spec["reference"]["manifest_sha256"]})
        result["synthetic_inventory"][split] = {
            **receipt, "sha256": digest(path), "path": path.relative_to(ROOT).as_posix(),
            "manifest_sha256": digest(descriptor),
        }
        publish(f"Saved audited Golden Synthetic {split} fixtures")

    result.update(status="measured", finished_at=now(), exclusions_sha256=digest(rules))
    publish("Saved both independent catalog-validated Golden Synthetic splits")


if __name__ == "__main__":
    main()
