"""Round-trip every synthetic record through its intended supplier file format."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

from breadth_datasets import folding, manifest_path
from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, SOURCE_TASK, TASK, update_current

CHUNK = 1250


def verified_rows(manifest):
    path = (ROOT / manifest["path"]).resolve()
    if not path.is_relative_to(FOLDER) or digest(path) != manifest["sha256"]:
        raise ValueError("The stored source-shaped data changed")
    payload = sha256()
    with gzip.open(path, "rb") as stream:
        for line in stream:
            payload.update(line)
            yield json.loads(line)
    if payload.hexdigest() != manifest["payload_sha256"]:
        raise ValueError("A source-shaped record payload has changed")


def write_fixture(samples, folder, format_name, locale):
    from golden_inputs import legacy_xml_export, table_archive, workbook_export, xml_export

    if format_name == "flat-json":
        path = folder / "products.json"
        payload = [{"SKU": row["id"], "Language": row["language"], "Name": row["input"]["name"],
                    "Description": row["input"]["description"], **row["input"]["attributes"]}
                   for row in samples]
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path
    if format_name == "supplier-xlsx":
        path = folder / "articles.xlsx"
        workbook_export(path, samples)
        return path
    if format_name in {"supplier-tsv", "supplier-zip-tsv"}:
        path = folder / "table.zip"
        table_archive(path, samples)
        if format_name == "supplier-tsv":
            with ZipFile(path) as archive:
                table = folder / "table.txt"
                table.write_bytes(archive.read("articles.txt"))
            return table
        return path
    path = folder / "articles.xml"
    if format_name == "legacy-xml":
        legacy_xml_export(path, samples, locale)
    else:
        xml_export(path, samples, locale)
    if format_name == "webshop-zip-xml":
        bundle = folder / "webshop.zip"
        with ZipFile(bundle, "w", compression=ZIP_DEFLATED) as archive:
            archive.write(path, "webshop.xml")
        return bundle
    if format_name not in {"legacy-xml", "webshop-xml"}:
        raise ValueError(f"Unknown supplier fixture format: {format_name}")
    return path


def expected_cues(catalog, row, product):
    recorded = folding(product.evidence)
    if leaf := row["expected"]:
        wanted = folding(catalog.nodes[leaf][row["language"]])
        return bool(wanted and f" {wanted} " in f" {recorded} ")
    labels = [catalog.nodes[leaf][row["language"]] for leaf in row["possible_leaves"]]
    return (folding(row["input"]["description"]) in recorded
            and all(folding(label) in recorded for label in labels))


def round_trip(catalog, parse, groups, split, directory, stream, report, examples):
    for (format_name, locale), records in groups.items():
        path = write_fixture(records, directory, format_name, locale)
        expected = {row["id"]: row for row in records}
        observed = set()
        counterparts = defaultdict(Counter)
        for product in parse(path, path.suffix.lower()):
            if product.reason or product.product_id not in expected or product.product_id in observed:
                report["unexpected_parser_records"] += 1
                if len(examples) < 30:
                    examples.append({"split": split, "format": format_name, "reason": product.reason,
                                     "locator": product.location, "kind": "unexpected or duplicate record"})
                continue
            observed.add(product.product_id)
            row = expected[product.product_id]
            cues = expected_cues(catalog, row, product)
            declared = row["language"].split("-")[0]
            actual = product.language.split("-")[0]
            for scope in ("total", format_name, row["layout"] + " · " + row["language"]):
                stats = counterparts[scope]
                stats["identified"] += 1
                stats["cues_preserved"] += cues
                stats["language_matched"] += actual == declared
                stats["language_und"] += actual == "und"
                stats["language_incorrect"] += actual not in {"und", declared}
                stats["reviews"] += row["expected"] is None
            if (not cues or actual not in {"und", declared}) and len(examples) < 30:
                examples.append({"id": row["id"], "format": format_name, "kind": row["kind"], "split": split,
                                 "expected_locale": row["language"], "observed_locale": product.language,
                                 "retained_cues": cues, "expected": row["expected"]})
            value = {"id": row["id"], "group": row["group"], "expected": row["expected"],
                     "language": product.language, "fixture_language": row["language"], "format": format_name,
                     "kind": row["kind"], "evidence": product.evidence, "cues_preserved": cues,
                     "layout": row["layout"], "possible_leaves": row.get("possible_leaves", [])}
            stream.write((json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
        report["missing_identifiers"] += len(expected.keys() - observed)
        for scope, stats in counterparts.items():
            report["scopes"][scope].update(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    progress = read_json(PROGRESS)
    if digest(RELEASE / "manifest.json") != config["release_sha256"]:
        raise ValueError("The source parser bundle changed")
    helper = SOURCE_TASK / "tools/golden_inputs.py"
    if digest(helper) != config["format_writer_sha256"]:
        raise ValueError("The shared supplier fixture writer changed")
    sys.path.insert(0, str(RELEASE))
    sys.path.append(str(SOURCE_TASK / "tools"))
    from runtime.catalog import Catalog
    from runtime.supplier_input import iter_file_products
    catalog = Catalog(CATALOG)
    started = perf_counter()
    panels = {}
    examples = []
    deadline = datetime.fromisoformat(progress["deadline"])
    for split, checksum in config["splits"].items():
        document = manifest_path(split)
        if digest(document) != checksum:
            raise ValueError("A reviewed training or evaluation split changed")
        manifest = read_json(document)
        rows = verified_rows(manifest)
        target = FOLDER / f"round-tripped-{split}.jsonl.gz"
        info = {"target": manifest["records"], "processed": 0, "missing_identifiers": 0,
                "unexpected_parser_records": 0, "scopes": defaultdict(Counter)}
        recent = perf_counter()
        with target.open("xb") as output, gzip.GzipFile(filename="", fileobj=output, mode="wb", compresslevel=2, mtime=0) as stream:
            while chunk := list(islice(rows, CHUNK)):
                if perf_counter() - started > config["worker_soft_limit_seconds"] or (deadline - datetime.now(timezone.utc)).total_seconds() < 30:
                    break
                by_format = defaultdict(list)
                for row in chunk:
                    by_format[row["format"], row["language"]].append(row)
                with TemporaryDirectory(dir=FOLDER, prefix="fixture-") as temporary:
                    round_trip(catalog, iter_file_products, by_format, split, Path(temporary), stream, info, examples)
                info["processed"] += len(chunk)
                if perf_counter() - recent >= 12:
                    recent = perf_counter()
                    update_current(phase=f"Round-tripped {info['processed']:,} {split} records through supplier readers",
                                   ingestion_metrics={f"{split} processed": info["processed"],
                                                      f"{split} missing identifiers": info["missing_identifiers"]})
        info.update(path=target.relative_to(ROOT).as_posix(), sha256=digest(target), source_sha256=manifest["sha256"],
                    complete=info["processed"] == manifest["records"])
        panels[split] = info
        if not info["complete"]:
            break
    receipt = FOLDER / "breadth-ingestion.json"
    write_json(receipt, {"panels": panels, "examples": examples, "seconds": perf_counter() - started})
    update_current(phase="Saved per-format identifier, language, and product-evidence preservation",
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)},
                   ingestion_metrics={f"{split} {key}": value for split, stats in panels.items()
                                      for key, value in (("processed", stats["processed"]),
                                          ("missing IDs", stats["missing_identifiers"]),
                                          ("cues retained", stats["scopes"]["total"].get("cues_preserved", 0)),
                                          ("language matched", stats["scopes"]["total"].get("language_matched", 0)))},
                   device="cpu")


if __name__ == "__main__":
    main()
