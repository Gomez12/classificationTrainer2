"""Count and sample new supplier exports while keeping source labels unverified."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
import heapq
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import monotonic
from unicodedata import normalize
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from defusedxml.common import DefusedXmlException

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from teacher import FOLDER, INPUT, PROGRESS, RELEASE, TASK, update_current


def vendor_scope(relative, metadata):
    name = Path(relative).stem.casefold()
    prefixes = {"ifm_": "ifm", "lts_": "LTS", "siblik_": "Siblik", "kaiser": "KAISER",
                "excel_de-kaiser-": "KAISER", "bmecat3.1_etim10_": "EGH-SUJ", "bmecat5.0_etim10_": "EGH-SUJ",
                "datanorm4_": "EGH-SUJ", "excel-preisliste_": "EGH-SUJ"}
    for prefix, member in prefixes.items():
        if name.startswith(prefix):
            return member
    return metadata.get("supplier") or relative


def pdf_profile(path):
    tools = {name: shutil.which(name) for name in ("pdfinfo", "pdftotext")}
    if not all(tools.values()):
        return {"format": "PDF catalog", "pages": None, "text_sample": "PDF readers unavailable"}
    summary = subprocess.run((tools["pdfinfo"], str(path)), check=True, capture_output=True, text=True, timeout=20).stdout
    count = int(re.search(r"^Pages:\s+(\d+)$", summary, flags=re.MULTILINE)[1])
    pages = sorted({max(1, min(count, page)) for page in (2, 10, count // 2, count - 3)})
    samples = {}
    for page in pages:
        result = subprocess.run((tools["pdftotext"], "-f", str(page), "-l", str(page), "-layout", str(path), "-"),
                                check=True, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=16)
        samples[page] = {"nonempty_lines": sum(bool(line.strip()) for line in result.stdout.splitlines()),
                         "text_characters": len(result.stdout.strip())}
    return {"format": "PDF catalog", "pages": count, "sampled_pages": samples}


def sample_record(samples, relative, product, cap):
    identity = sha256(f"{relative}|{product.product_id}|{product.location}".encode()).hexdigest()
    entry = (-int(identity, 16), product.location, product)
    if len(samples) < cap:
        heapq.heappush(samples, entry)
    elif entry[0] > samples[0][0]:
        heapq.heapreplace(samples, entry)


def profile_file(path, relative, checksum, parser, stop, sample_target):
    started = monotonic()
    base = {"sha256": checksum, "bytes": path.stat().st_size, "scope": "downloaded source with no assigned EZ-base labels"}
    if path.suffix.lower() == ".pdf":
        try:
            info = pdf_profile(path)
        except (subprocess.SubprocessError, OSError, TypeError, ValueError) as error:
            info = {"format": "PDF catalog", "pages": None, "parser_issue": type(error).__name__}
        return {**base, **info, "articles": None, "groups": None, "identified": 0, "declared_language": "und",
                "failures": {"article boundaries not established": 1}, "seconds": monotonic() - started}, (), set()

    metadata = {}
    counts, failures, languages = Counter(), Counter(), Counter()
    groups, samples = set(), []
    complete = True
    try:
        for product in parser(path, metadata):
            counts["articles"] += 1
            languages[product.language] += 1
            if product.reason:
                failures[product.reason] += 1
            if product.product_id:
                counts["identified"] += 1
                groups.add(normalize("NFC", product.product_id.strip()))
                if product.evidence.startswith(("Name: ", "Description: ")) or any(
                    field in product.evidence for field in (" | Name: ", " | Description: ")
                ):
                    counts["description available"] += 1
                sample_record(samples, relative, product, sample_target)
            if counts["articles"] % 1024 == 0 and monotonic() >= stop:
                complete = False
                break
    except (OSError, ValueError, ImportError, DefusedXmlException, ParseError, BadZipFile) as error:
        complete = False
        failures[type(error).__name__] += 1
    if not counts["articles"] and not failures:
        failures["no recognized product rows"] += 1
    if counts["identified"] > counts["description available"]:
        failures["identified article lacks a mapped description"] = counts["identified"] - counts["description available"]
    if "localized_evidence" in metadata:
        metadata["localized_evidence"] = sorted(metadata["localized_evidence"])
    declared = metadata.get("languages", [])
    vendor = vendor_scope(relative, metadata)
    doc = {**base, **metadata, **counts, "format": metadata.get("format", path.suffix.lower()),
           "articles": counts["articles"], "identified": counts["identified"], "groups": len(groups),
           "declared_language": ", ".join(declared) or "und", "detected_languages": languages,
           "complete": complete, "supplier_group": vendor, "failures": failures, "seconds": monotonic() - started}
    return doc, ({"file": relative, "supplier_group": vendor, **asdict(item)} for _, _, item in sorted(samples)), groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=25)
    if "xls_wheel" in config:
        sys.path.insert(0, str(ROOT / config["xls_wheel"]))
    sys.path.insert(0, str(RELEASE))
    from runtime.supplier_input import iter_file_products
    from tasks.ezbaseclassification.deliverables.agenttrained.runtime.downloaded_supplier import records_for

    profiles, groups_by_vendor = {}, defaultdict(set)
    snippets = []
    examples = []
    for relative, checksum in config["new_files"].items():
        if monotonic() >= stop:
            break
        path = (INPUT / relative).resolve()
        if not path.is_relative_to(INPUT) or config["inputs"][path.relative_to(ROOT).as_posix()] != checksum:
            raise ValueError("A new source differs from its verified intake fingerprint")
        data, sampled, groups = profile_file(path, relative, checksum, records_for, stop, config["samples_per_file"])
        profiles[relative] = data
        snippets.extend(sampled)
        if groups:
            groups_by_vendor[data["supplier_group"]].update(groups)
        if relative in config.get("baseline_probe", ()):
            stream = iter_file_products(path, path.suffix.casefold())
            try:
                first = next(stream, None)
            finally:
                stream.close()
            examples.append({"file": relative, "legacy_id": bool(first and first.product_id),
                             "legacy_reason": first.reason if first else "no product records", "new_ids": data["identified"]})
        if len(profiles) % 8 == 0:
            update_current(phase=f"Profiled {len(profiles)} of {len(config['new_files'])} downloaded files",
                           hill_metrics={"files profiled": len(profiles), "records with IDs": sum(x["identified"] for x in profiles.values())},
                           device="cpu")
    if not profiles:
        raise TimeoutError("No downloaded input profile completed")
    sample = persist(FOLDER / f"{config['id']}-unlabeled-sample.jsonl.gz", snippets)
    local = FOLDER / f"{config['id']}.json"
    write_json(local, {"files": profiles, "format_counts": Counter(row["format"] for row in profiles.values()),
                       "sample": sample, "legacy_parser_probes": examples,
                       "articles": sum(row["articles"] or 0 for row in profiles.values()),
                       "identified": sum(row["identified"] for row in profiles.values()),
                       "per_file_article_groups": sum(row["groups"] or 0 for row in profiles.values()),
                       "distinct_within_supplier_scope": {key: len(values) for key, values in groups_by_vendor.items()},
                       "scope_note": "Group counts compare normalized supplier article IDs. Cross-format identities with different strings are unresolved.",
                       "files_expected": len(config["new_files"]), "seconds": monotonic() - started})
    update_current(phase=f"Profiled {len(profiles)} downloaded files and froze {sample['records']} unlabeled records",
                   hill_metrics={"new input files examined": len(profiles), "sampled supplier articles": sample["records"]},
                   provenance={"path": local.relative_to(ROOT).as_posix(), "sha256": digest(local)}, device="cpu")


if __name__ == "__main__":
    main()
