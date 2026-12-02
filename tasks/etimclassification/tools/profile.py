"""Inventory ETIM sources and retain a bounded, group-diverse supplier annotation pool."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from io import BufferedReader
from pathlib import Path
from zipfile import ZipFile

from runtime.sources import archive_members, delimited_records, load_catalogs, xml_rows

ROOT = Path("input")
OUTPUT = Path("../../.artifacts/etimclassification")
LIMIT = 12000


def source_priority(path):
    return (not path.name.startswith(("LTS_", "Siblik_", "BMEcat", "KAISER", "ASSMANN", "bmecat_")),
            path.as_posix())


def scan(path):
    name = path.relative_to(ROOT).as_posix()
    stats = {"source": name, "bytes": path.stat().st_size, "format": path.suffix.lower(),
             "articles": 0, "identified": 0, "annotated": 0, "coverage": "inventory_only"}
    counts = Counter()
    languages = Counter()
    groups = set()
    sampled = Counter()
    examples = []
    metadata = {}

    def scan_stream(stream, locator, limit=None):
        rows = xml_rows(stream, locator, metadata) if Path(locator).suffix.lower() == ".xml" else delimited_records(stream, locator, "nl")
        for row in rows:
            stats["articles"] += 1
            if row["product_id"]:
                stats["identified"] += 1
                groups.add(row["group_id"])
                languages.update(row["evidence"].keys())
                systems = {system for system, _, _ in row["annotations"]}
                counts.update(systems)
                etim = [a for a in row["annotations"] if a[0].upper().startswith("ETIM")]
                if etim:
                    stats["annotated"] += 1
                    key = row["group_id"]
                    if row["evidence"] and sampled[key] < 4 and len(examples) < LIMIT:
                        row["annotations"] = etim
                        examples.append(row)
                        sampled[key] += 1
            if limit and stats["articles"] >= limit:
                break

    try:
        if path.suffix.lower() == ".xml":
            with path.open("rb") as stream:
                scan_stream(stream, name)
            stats["coverage"] = "full_xml_scan"
        elif path.suffix.lower() == ".zip":
            with ZipFile(path) as bundle:
                stats["members"] = {}
                for item in archive_members(bundle):
                    stats["members"][item.filename] = item.file_size
                    with bundle.open(item) as member:
                        scan_stream(BufferedReader(member), f"{name}!{item.filename}", limit=1500)
            stats["coverage"] = "sampled_archive"
        elif path.suffix.lower() in {".txt", ".csv"}:
            with path.open("rb") as stream:
                scan_stream(stream, name, limit=1500)
            stats["coverage"] = "sampled_delimited"
    except Exception as error:
        stats["coverage"] = "partial_xml_scan"
        stats["error"] = type(error).__name__ + ": " + str(error)
    stats.update(product_groups=len(groups), languages=dict(languages), systems=dict(counts),
                 xml_root=metadata.get("root"), supplier=metadata.get("supplier"),
                 retained_annotations=len(examples))
    return stats, examples


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    files = sorted((p for p in ROOT.rglob("*") if p.is_file() and not p.is_symlink()
                    and not p.name.startswith(".")), key=source_priority)
    catalogs = load_catalogs(Path("references/raw").glob("*/*.zip"))
    with (OUTPUT / "catalogs.json").open("w") as stream:
        json.dump(catalogs, stream, ensure_ascii=False, separators=(",", ":"))
    with ProcessPoolExecutor(max_workers=8) as pool, (OUTPUT / "supplier.jsonl").open("w") as stream:
        profile = []
        for stats, examples in pool.map(scan, files):
            profile.append(stats)
            print(json.dumps(stats, ensure_ascii=True), flush=True)
            for row in examples:
                row["row_id"] = sha256(f'{row["source"]}:{row["ordinal"]}'.encode("utf-8", "surrogateescape")).hexdigest()[:20]
                stream.write(json.dumps(row, ensure_ascii=True) + "\n")
    (OUTPUT / "profile.json").write_text(json.dumps(profile, indent=2) + "\n")


if __name__ == "__main__":
    main()
