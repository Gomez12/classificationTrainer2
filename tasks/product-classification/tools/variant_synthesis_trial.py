"""Measure catalog-grounded synthetic variant coverage and sealed-parser compatibility."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from archive_trial import reader
from catalog_breadth_data import Catalog, ROOT, TASK
from framework.datasets.registry import read_jsonl, validate_split_groups
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from golden_inputs import supplier_products
from long_trial import page
from xml_context_evidence import NUMBERED_SPECIFICATION
import article_series_data
import catalog_article_role_data
import natural_product_evidence_data
import sold_configuration_data
import variant_role_data
import xml_provenance_data


CORPORA = {
    article_series_data.STEM: article_series_data,
    catalog_article_role_data.STEM: catalog_article_role_data,
    variant_role_data.STEM: variant_role_data,
    sold_configuration_data.STEM: sold_configuration_data,
    xml_provenance_data.STEM: xml_provenance_data,
    natural_product_evidence_data.STEM: natural_product_evidence_data,
}


def verify_group_context(row, product):
    expected = row["input"].get("group_specifications", ())
    if not expected:
        return False
    fields = [part.partition(": ") for part in product.evidence.split(" | ")]
    actual = [value for name, separator, value in fields
              if separator and NUMBERED_SPECIFICATION.fullmatch(name.casefold())]
    if actual != [" ".join(value.split()) for value in expected]:
        raise ValueError("Numbered WebshopXML group context changed during normalization")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    number, folder = spec["round"], args.spec.parent
    session = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=15)
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
              "metrics": {}, "device": "cpu", "synthetic_inventory": {}}

    def available():
        return monotonic() < args.deadline - 15 and datetime.now(timezone.utc) < wall

    def publish(phase):
        memory = getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        result.update(phase=phase, updated_at=now(), peak_process_rss_bytes=memory)
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    publish("Verifying the catalog and the sealed supplier readers")
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    catalog_source = bundle / manifest["catalog"]["path"]
    catalog = Catalog(catalog_source)
    if catalog.version != spec["catalog_version"]:
        raise ValueError("This generation run requires the pinned catalog")
    parse = reader(bundle, "variant_synthesis_runtime")
    output = folder / f"variant-corpus-{number:02}"
    output.mkdir(exist_ok=False)
    corpus = CORPORA[spec.get("corpus", variant_role_data.STEM)]
    splits = getattr(corpus, "SPLITS", None) or tuple(corpus.QUOTAS)
    publish("Generating disjoint examples for " + ", ".join(splits))
    script = Path(corpus.__file__)
    command = [sys.executable, "-B", str(script), "--catalog", str(catalog_source), "--output", str(output)]
    dataset_id = corpus.STEM
    if authored := spec.get("authored_product_evidence"):
        source = (TASK / authored["source"]).resolve()
        if (corpus is not natural_product_evidence_data
                or not source.is_relative_to(TASK / "experiments/candidates")
                or digest(source) != authored["sha256"]):
            raise ValueError("The supplied authored product corpus differs from its registered source")
        dataset_id = identifier(authored["dataset_id"])
        command.extend(("--authored", str(source), "--dataset-id", dataset_id))
    subprocess.run(command, cwd=ROOT, check=True)
    sets = {split: read_jsonl(output / f"{dataset_id}-{split}.jsonl") for split in splits}
    validate_split_groups(sets, lambda row: (row["group"], row["evidence_key"]))
    complete = True
    leaf_ids = set(catalog.leaves)
    with TemporaryDirectory(dir=folder) as tmp:
        fixtures = Path(tmp)
        for split, records in sets.items():
            if not available():
                complete = False
                break
            path = output / f"{dataset_id}-{split}.jsonl"
            descriptor = read_json(path.with_suffix(".manifest.json"))
            if (descriptor["record_count"], descriptor["sha256"]) != (len(records), digest(path)):
                raise ValueError("Synthetic artifact disagrees with its manifest")
            if not all(row["expected"] is None or row["expected"] in leaf_ids for row in records):
                raise ValueError("A created example points outside the catalog")
            if (len(records) != len({row["id"] for row in records})
                    or len(records) != len({row["evidence_key"] for row in records})):
                raise ValueError("Synthetic identities or evidence repeat")
            containers = fixtures / split
            containers.mkdir()
            parsed = supplier_products(records, containers, parse)
            stable = sum(row["id"] == parsed[row["id"]].product_id and not parsed[row["id"]].reason
                         and bool(parsed[row["id"]].evidence) for row in records)
            if stable != len(records):
                raise ValueError("The standalone readers changed or lost synthetic article identities")
            numbered = sum(verify_group_context(row, parsed[row["id"]]) for row in records)
            result["synthetic_inventory"][split] = {
                "records": len(records), "positives": sum(row["expected"] is not None for row in records),
                "groups": len({row["group"] for row in records}), "families": descriptor["families"],
                "branches": descriptor["branches"],
                "formats": dict(Counter(row["format"] for row in records)),
                "languages": dict(Counter(row["language"] for row in records)),
                "verified_parsing": stable, "path": path.relative_to(ROOT).as_posix(),
                "sha256": descriptor["sha256"], "manifest_sha256": digest(path.with_suffix(".manifest.json")),
            }
            if numbered:
                result["synthetic_inventory"][split]["verified_numbered_group_context"] = numbered
            publish(f"Verified {stable:,} {split} example identities and the full catalog paths")
    result.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved synthetic coverage and parser checks for Teacher review")


if __name__ == "__main__":
    main()
