"""Bound untrusted archive processing and read spreadsheet values without evaluating formulas."""

from contextlib import contextmanager
from io import BytesIO
from pathlib import PurePosixPath
from stat import S_ISLNK
from zipfile import ZipFile

MAX_FILE = 48 * 1024 * 1024
MAX_EXPANDED = 160 * 1024 * 1024


@contextmanager
def checked_zip(raw):
    with ZipFile(BytesIO(raw)) as archive:
        members = archive.infolist()
        if len(members) > 2000 or sum(member.file_size for member in members) > MAX_EXPANDED:
            raise ValueError("Archive exceeds the expanded size or member count limit")
        seen = set()
        for member in members:
            name = member.filename
            path = PurePosixPath(name)
            if (name in seen or path.is_absolute() or ".." in path.parts or "\\" in name
                    or ":" in path.parts[0] or S_ISLNK(member.external_attr >> 16)
                    or member.flag_bits & 1 or member.file_size > MAX_FILE):
                raise ValueError("Archive contains an unsafe, encrypted or oversized member")
            seen.add(name)
        yield archive


def spreadsheet(raw):
    from openpyxl import load_workbook

    with checked_zip(raw) as archive:
        if any(name.endswith("vbaProject.bin") for name in archive.namelist()):
            raise ValueError("Macro-enabled workbooks are unsupported")
    workbook = load_workbook(BytesIO(raw), read_only=True, data_only=True, keep_links=False)
    try:
        for sheet in workbook.worksheets:
            sheet.reset_dimensions()
            yield sheet.title, sheet.iter_rows(values_only=True)
    finally:
        workbook.close()
