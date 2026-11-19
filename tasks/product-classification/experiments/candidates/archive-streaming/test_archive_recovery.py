"""Keep compressed-data failures inside the runtime input contract."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZIP_DEFLATED, ZipFile

from runtime.supplier_input import iter_file_products


class ArchiveRecoveryTests(TestCase):
    def test_malformed_deflate_returns_an_input_failure(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.zip"
            name = "payload.xml"
            with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
                archive.writestr(name, "<Webshop><ArticleGroups/></Webshop>")
            raw = bytearray(path.read_bytes())
            compressed_start = 30 + len(name)
            raw[compressed_start] = 7  # Reserved DEFLATE block type in this test fixture.
            path.write_bytes(raw)
            failure, = iter_file_products(path, ".zip")
            self.assertEqual(failure.reason, "malformed_or_unsafe_input")
