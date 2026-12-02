"""Profile supplier inputs and retain a private group-diverse evidence sample."""

from collections import Counter
from csv import Error as DelimitedError
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import file_digest, sha256
from heapq import heappush, heapreplace
from io import BufferedReader
from itertools import islice
import json
from pathlib import Path
import sys
from time import monotonic
from zipfile import ZipFile
from urllib.parse import urlsplit

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK / "assets/python/source-readers"))
sys.path.insert(0, str(TASK / "deliverables/agenttrained/runtime"))
import supplier_sources as readers
from trade_fields import valid_gtin
from defusedxml.common import DefusedXmlException


def profile(path, archive_limit):
    started = monotonic()
    name = path.name
    stats = {"source": name, "format": path.suffix.lower(), "bytes": path.stat().st_size,
             "articles": 0, "identified": 0, "gtin_present": 0, "gtin_valid": 0, "unreadable": []}
    groups, suppliers = set(), set()
    languages = Counter()
    record_errors = Counter()
    examples = []

    def scan(rows, limit=None):
        truncated = False
        for ix, row in enumerate(islice(rows, None if limit is None else limit + 1)):
            if limit is not None and ix == limit:
                truncated = True
                break
            if row.get("input_error") and row.get("ordinal") is None:
                stats["unreadable"].append({"source": row["source"], "reason": row["input_error"]})
                continue
            stats["articles"] += 1
            if not row.get("product_id"):
                record_errors[row.get("input_error", "missing_product_id")] += 1
                continue
            stats["identified"] += 1
            gtin = row.get("gtin")
            if gtin:
                stats["gtin_present"] += 1
                stats["gtin_valid"] += valid_gtin(gtin)
            group = row["supplier_id"], row["group_id"]
            first_in_group = group not in groups
            groups.add(group)
            if row["supplier_id"]:
                suppliers.add(row["supplier_id"])
            languages.update(row["evidence"].keys() or ["unknown"])
            if first_in_group and any(row["evidence"].values()):
                identity = repr(group).encode("utf-8")
                score = int.from_bytes(sha256(identity).digest()[:8], "big")
                sample_row = {key: value for key, value in row.items() if key != "explicit_fields"}
                item = (-score, stats["articles"], sample_row)
                if len(examples) < 450:
                    heappush(examples, item)
                elif item > examples[0]:
                    heapreplace(examples, item)
        return truncated

    def stream_rows(stream, source):
        if source.lower().endswith(".xml"):
            return readers.xml_rows(stream, source, {})
        return readers.delimited_records(stream, source, "nl")

    try:
        suffix = path.suffix.lower()
        if suffix == ".zip":
            stats["scope"] = "full archive payload"
            stats["members"] = {}
            with ZipFile(path) as archive:
                for member in readers.archive_members(archive):
                    stats["members"][member.filename] = member.file_size
                    with BufferedReader(archive.open(member)) as stream:
                        if scan(stream_rows(stream, f"{name}!{member.filename}"), archive_limit):
                            stats["scope"] = "bounded archive sample"
        elif suffix in {".xml", ".txt", ".tsv", ".csv"}:
            stats["scope"] = "full file"
            with path.open("rb") as stream:
                scan(stream_rows(stream, name))
        elif suffix == ".xlsx":
            stats["scope"] = "full workbook"
            scan(readers.spreadsheet_records(path))
        elif suffix == ".pdf":
            from pypdf import PdfReader
            pdf = PdfReader(path)
            stats["scope"] = "page structure only"
            stats["pages"] = len(pdf.pages)
            stats["text_sample_pages"] = sum(bool(page.extract_text().strip()) for page in islice(pdf.pages, 4))
            families = set()
            for page in pdf.pages:
                for reference in page.get("/Annots", []):
                    action = reference.get_object().get("/A") or {}
                    address = urlsplit(str(action.get("/URI", "")))
                    if address.hostname == "www.festo.com" and address.path.startswith("/catalogue/"):
                        families.add(address.path)
            stats["linked_pdf_series"] = len(families)
            stats["unreadable"].append({"source": name, "reason": "Series links do not identify individual trade items"})
    except (OSError, ValueError, SyntaxError, RuntimeError, DelimitedError, DefusedXmlException) as error:
        stats["scope"] = "partial"
        stats["unreadable"].append({"source": name, "reason": f"{type(error).__name__}: {error}"})
    with path.open("rb") as stream:
        stats["sha256"] = file_digest(stream, "sha256").hexdigest()
    stats.update(groups=len(groups), suppliers=len(suppliers), languages=dict(languages),
                 record_errors=dict(record_errors),
                 evidence_sample_groups=len(examples), elapsed_seconds=round(monotonic() - started, 2))
    return stats, [row for _, _, row in sorted(examples, key=lambda item: item[1])]


def main(output, archive_limit, file_names=()):
    files = sorted(p for p in (TASK / "input/DirtyInputData").iterdir()
                   if p.is_file() and not p.is_symlink() and not p.name.startswith(".") and (not file_names or p.name in file_names))
    output.mkdir(parents=True, exist_ok=True)
    completed = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        pending = {pool.submit(profile, path, archive_limit): path for path in files}
        for future in as_completed(pending):
            stats, examples = future.result()
            completed[pending[future]] = (stats, examples)
            print(json.dumps(stats), flush=True)
            (output / "profile-progress.json").write_text(
                json.dumps([value[0] for value in completed.values()], indent=2) + "\n")
    results = [completed[path] for path in files]
    (output / "profile.json").write_text(json.dumps([stats for stats, _ in results], indent=2) + "\n")
    with (output / "sample.jsonl").open("w", encoding="utf-8") as stream:
        for _, examples in results:
            for row in examples:
                stream.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) or None, sys.argv[3:])
