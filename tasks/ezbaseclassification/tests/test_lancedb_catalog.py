import gzip
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from framework.methodology.state import ROOT, digest
from lancedb_catalog import CatalogSearch, build_index


@unittest.skipUnless(find_spec("lancedb"), "Optional Teacher LanceDB dependency is unavailable")
class CatalogGenerationTests(unittest.TestCase):
    def test_publisher_changes_keep_previous_generation_searchable(self):
        leaf = "1/2/3/4"
        with TemporaryDirectory(dir=ROOT) as temporary:
            path = Path(temporary)
            index = path / "indexes"
            original = self.snapshot(path, "ezbase-original", leaf, "smeerspray")
            first = build_index(index, original, digest(original))
            reused = build_index(index, original, digest(original))
            self.assertEqual(reused, {**first, "reused": True})

            replacement = self.snapshot(path, "ezbase-updated", leaf, "smeerolie")
            latest = build_index(index, replacement, digest(replacement))
            self.assertNotEqual(first["path"], latest["path"])
            self.assertFalse(latest["reused"])
            retained = CatalogSearch(ROOT / first["path"], "ezbase-original", digest(original))
            updated = CatalogSearch(ROOT / latest["path"], "ezbase-updated", digest(replacement))
            self.assertEqual(retained.rank("smeerspray", "nl-NL", 200), [[leaf]])
            self.assertEqual(updated.rank("smeerolie", "nl", 200), [[leaf]])
            self.assertEqual(updated.rank("smeeroliën", "nl", 200, compounds=True), [[leaf]])
            self.assertEqual(updated.rank("smeerspray", "nl", 200), [[]])
            self.assertEqual(updated.rank("lubrifiant", "fr-FR", 10, family=True), [[leaf]])
            self.assertEqual(updated.rank("   ", "nl", 200), [])
            with self.assertRaisesRegex(ValueError, "differs from the verified catalog"):
                CatalogSearch(ROOT / first["path"], "ezbase-updated", digest(replacement))
            with self.assertRaisesRegex(ValueError, "snapshot failed verification"):
                build_index(index, replacement, digest(original))

    @staticmethod
    def snapshot(root, version, leaf, label):
        path = root / f"{version}.json.gz"
        payload = {"system": "EZ-base", "version": version, "languages": ["nl-NL", "fr"],
                   "nodes": {"1": {"nl-NL": "Chemie", "fr": "Chimie"},
                             "1/2": {"nl-NL": "Olie", "fr": "Huile"},
                             "1/2/3": {"nl-NL": "Smeermiddel", "fr": "Lubrifiant"},
                             leaf: {"nl-NL": label, "fr": "Huile technique"}}}
        path.write_bytes(gzip.compress(json.dumps(payload).encode(), mtime=0))
        return path
