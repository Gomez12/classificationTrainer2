"""Sample supplier exports for the Teacher's terminology review."""

from itertools import islice
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

TASK = Path(__file__).resolve().parents[1]


def sample_xml(stream):
    # A bounded prefix is useful even when the source is not seekable.
    parser = ET.XMLPullParser(events=("end",))
    rows = []
    for _ in range(64):
        chunk = stream.read(16384)
        if not chunk or b"<!DOCTYPE" in chunk.upper():
            break
        parser.feed(chunk)
        for _, elem in parser.read_events():
            value = " ".join((elem.text or "").split())
            field = elem.tag.rsplit("}", 1)[-1]
            if field.lower() in {"url", "thumbnailurl", "image", "link"}:
                elem.clear()
                continue
            if 12 <= len(value) <= 500 and len(re.findall(r"[^\W\d_]+", value)) >= 2:
                rows.append([field, value])
            elem.clear()
            if len(rows) >= 40:
                return rows
    return rows


def sample_text(stream):
    rows = []
    for line in stream.read(262144).decode("utf-8-sig", errors="replace").splitlines()[:60]:
        rows.extend(value.strip() for value in re.split(r"[\t|;]", line)
                    if 12 <= len(value.strip()) <= 400 and " " in value.strip())
    return rows[:40]


def sample(path):
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        from openpyxl import load_workbook

        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            return {sheet.title: [[str(cell)[:350] for cell in row if cell is not None]
                                  for row in islice(sheet.values, 12)]
                    for sheet in workbook.worksheets[:3]}
        finally:
            workbook.close()
    if suffix == ".pdf":
        from pypdf import PdfReader

        pdf = PdfReader(path)
        return {"pages": len(pdf.pages), "sample": [page.extract_text()[:1800] for page in pdf.pages[:5]]}
    if suffix == ".zip":
        with ZipFile(path) as archive:
            output = {}
            for member in archive.infolist():
                kind = Path(member.filename).suffix.lower()
                if "__MACOSX" in Path(member.filename).parts or Path(member.filename).name.startswith("._"):
                    continue
                if kind not in {".xml", ".txt", ".csv", ".tsv"} or len(output) >= 4:
                    continue
                with archive.open(member) as stream:
                    output[member.filename] = sample_xml(stream) if kind == ".xml" else sample_text(stream)
            return output
    with path.open("rb") as stream:
        return sample_xml(stream) if suffix == ".xml" else sample_text(stream)


if __name__ == "__main__":
    items = []
    for path in sorted((TASK / "input/DirtyInputData").iterdir()):
        if path.name.startswith(".") or not path.is_file():
            continue
        row = {"file": path.name, "format": path.suffix.lower(), "bytes": path.stat().st_size}
        try:
            row["sample"] = sample(path)
        except (OSError, ValueError, ET.ParseError) as exc:
            row["error"] = str(exc)
        items.append(row)
    print(json.dumps(items, ensure_ascii=True, indent=2))
