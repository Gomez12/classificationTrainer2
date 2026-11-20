"""Stream one bounded supplier XML or table payload from a local ZIP file."""

from contextlib import contextmanager
from dataclasses import dataclass, replace
from locale import windows_locale
from pathlib import PurePosixPath
from stat import S_ISLNK
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from defusedxml.ElementTree import iterparse

from .supplier_adapters import local_name, xml_records


MAX_ARCHIVE_BYTES = 512 * 1024 ** 2
MAX_XML_BYTES = 12 * 1024 ** 3
MAX_EXPANSION_RATIO = 80
PRIMARY_LANGUAGES = {7: "de", 9: "en", 12: "fr", 19: "nl"}


@dataclass(frozen=True)
class ArchiveMember:
    name: str
    archive: ZipFile
    info: ZipInfo

    def open(self, mode):
        if mode != "rb":
            raise ValueError("Supplier archives are read-only")
        return self.archive.open(self.info)


@contextmanager
def supplier_member(path, suffixes):
    if path.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError("Supplier ZIP exceeds its file size limit")
    with ZipFile(path) as archive:
        members = archive.infolist()
        if len(members) > 64:
            yield None
            return
        seen = set()
        payloads = []
        for member in members:
            name = member.filename
            inside = PurePosixPath(name)
            if (name in seen or not inside.parts or inside.is_absolute() or ".." in inside.parts
                    or "\\" in name or ":" in inside.parts[0] or S_ISLNK(member.external_attr >> 16)
                    or member.flag_bits & 1):
                raise ValueError("Supplier ZIP contains an unsafe or encrypted member")
            seen.add(name)
            if member.is_dir():
                continue
            if name.startswith("__MACOSX/") and inside.name.startswith("._") and member.file_size <= 1024 ** 2:
                continue
            payloads.append(member)
        if len(payloads) != 1 or PurePosixPath(payloads[0].filename).suffix.lower() not in suffixes:
            yield None
            return
        member = payloads[0]
        if (member.file_size > MAX_XML_BYTES
                or member.file_size > MAX_EXPANSION_RATIO * max(1, member.compress_size)
                or member.compress_type not in {ZIP_STORED, ZIP_DEFLATED}):
            raise ValueError("Supplier payload exceeds supported archive limits")
        yield ArchiveMember(f"{path.name}!{member.filename}", archive, member)


@contextmanager
def webshop_member(path):
    with supplier_member(path, {".xml"}) as view:
        if view is None:
            yield None
            return
        with view.open("rb") as stream:
            _, root = next(iterparse(stream, events=("start",), forbid_dtd=True, forbid_external=True))
        yield (view, archive_language(root.get("language"))) if local_name(root) == "Webshop" else None


def archived_products(member, language):
    for record in xml_records(member, lambda _: None):
        yield replace(record.product, language=language) if language else record.product


def archive_language(marker):
    if marker and marker.isascii() and marker.isdecimal() and len(marker) <= 6:
        code = int(marker)
        locale = PRIMARY_LANGUAGES.get(code) or windows_locale.get(code)
        if locale:
            return locale.replace("_", "-")
    return None
