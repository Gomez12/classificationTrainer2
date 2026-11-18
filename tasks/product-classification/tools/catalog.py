"""Download and normalize authoritative EZ-base multilingual workbooks."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK / "deliverables/agenttrained"))
from runtime.archives import MAX_FILE, spreadsheet

LANGUAGES = {"nl-NL": "NL", "de": "DE", "en": "EN", "fr": "FR"}
SOURCES = {
    language: f"https://file.ez-base.nl/Reports/Classification/EZ-baseClassification{suffix}.xlsx"
    for language, suffix in LANGUAGES.items()
}
HEADERS = tuple(f"Level{level} {field}" for level in range(1, 5) for field in ("Id", "Name"))


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def normalize(files):
    names, leaves, sources, node_counts = {}, set(), {}, {}
    for language in LANGUAGES:
        raw = files[language].read_bytes()
        paths = set()
        labels = {}
        local_parents = {}
        conflicts = []
        rows = 0
        for sheet, data in spreadsheet(raw):
            first = next(data, ())
            if first[:8] != HEADERS:
                raise ValueError(f"{language} {sheet} has unexpected classification headers")
            for number, row in enumerate(data, 2):
                if not any(cell is not None for cell in row):
                    continue
                ids = tuple(str(cell) for cell in row[:8:2] if cell is not None)
                if len(ids) != 4 or not all(re.fullmatch(r"[0-9]+", value) for value in ids):
                    raise ValueError(f"{language} {sheet} row {number} has invalid hierarchy IDs")
                rows += 1
                paths.add(ids)
                for depth, value in enumerate(row[1:8:2], 1):
                    prefix = ids[:depth]
                    node = (depth, ids[depth - 1])
                    if local_parents.setdefault(node, prefix) != prefix:
                        raise ValueError(f"{language} maps {node} to multiple parents")
                    description = str(value).strip() if value is not None else ""
                    if description and labels.setdefault(prefix, description) != description:
                        conflicts.append((prefix, description))
        if conflicts:
            raise ValueError(f"{language} has {len(conflicts)} conflicting descriptions. Example: {conflicts[0]}")
        if not paths or rows != len(paths):
            raise ValueError(f"{language} contains empty or duplicate leaf mappings")
        if leaves and paths != leaves:
            raise ValueError(f"{language} has {len(leaves - paths)} missing and {len(paths - leaves)} additional hierarchy paths")
        leaves = paths
        names[language] = labels
        node_counts[language] = {
            "described": len(labels), "missing": len(local_parents) - len(labels),
            "missing_paths": sorted(set(local_parents.values()) - labels.keys()),
        }
        sources[language] = {"url": SOURCES[language], "sha256": hashlib.sha256(raw).hexdigest(),
                             "bytes": len(raw), "rows": rows}
    nodes = {
        "/".join(path[:depth]): {
            language: labels[path[:depth]] for language, labels in names.items() if path[:depth] in labels
        }
        for path in sorted(leaves) for depth in range(1, 5)
    }
    body = {"system": "EZ-base", "languages": list(LANGUAGES), "nodes": nodes}
    version = "ezbase-" + hashlib.sha256(canonical(body)).hexdigest()[:20]
    return {**body, "version": version}, {
        "version": version, "sources": sources,
        "validation": {"compatible_hierarchies": True, "description_conflicts": 0,
                       "nodes_by_depth": dict(Counter(name.count("/") + 1 for name in nodes)),
                       "descriptions": node_counts},
    }


def publish(files, output):
    catalog, metadata = normalize(files)
    output.mkdir(parents=True, exist_ok=True)
    catalog_path = output / (catalog["version"] + ".json.gz")
    manifest_path = output / (catalog["version"] + ".source.json")
    compressed = gzip.compress(canonical(catalog), mtime=0)
    if not catalog_path.exists():
        with catalog_path.open("xb") as stream:
            stream.write(compressed)
    elif gzip.decompress(catalog_path.read_bytes()) != canonical(catalog):
        raise ValueError("A catalog version already exists with different content")
    report = {
        **metadata, "checked_at": datetime.now(timezone.utc).isoformat(),
        "snapshot_sha256": hashlib.sha256(catalog_path.read_bytes()).hexdigest(),
        "snapshot": catalog_path.name,
        "source_license": "No redistribution license identified in the source workbooks.",
    }
    if not manifest_path.exists():
        with manifest_path.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
    return report


def refresh(output):
    with TemporaryDirectory() as scratch:
        files = {}
        for language, url in SOURCES.items():
            with urlopen(url, timeout=60) as response:
                raw = response.read(MAX_FILE + 1)
            if len(raw) > MAX_FILE:
                raise ValueError(f"Workbook is too large: {language}")
            files[language] = Path(scratch) / (LANGUAGES[language] + ".xlsx")
            files[language].write_bytes(raw)
        return publish(files, output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--output", type=Path, default=TASK / "references/catalogs")
    config = parser.parse_args()
    if config.raw_dir:
        report = publish({language: config.raw_dir / f"{suffix}.xlsx"
                          for language, suffix in LANGUAGES.items()}, config.output)
    else:
        report = refresh(config.output)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
