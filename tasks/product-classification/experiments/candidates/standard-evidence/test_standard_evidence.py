"""Verify the direct rule's support and contradictory-evidence boundaries."""

import json
from pathlib import Path
import unittest

from runtime.catalog import Catalog
from runtime.ingest import normalized
from runtime.standard_evidence import StandardEvidence


class StandardEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        package = Path(__file__).resolve().parents[1]
        manifest = json.loads((package / "manifest.json").read_text())
        cls.catalog = Catalog(package / manifest["catalog"]["path"])
        cls.resolver = StandardEvidence(cls.catalog)
        cls.leaf = "1/1386/1525/1568"
        cls.labels = cls.catalog.nodes[cls.leaf]

    def evaluate(self, description=None):
        record = {"ProductId": "STANDARD-FIXTURE-01", "Name": self.labels["fr"], "Language": "fr"}
        if description is not None:
            record["Description"] = description
        return self.resolver.choose(normalized(record, "synthetic.json", "fixture:1"))

    def test_corroborating_cross_language_description(self):
        self.assertEqual(self.evaluate(f"[{self.labels['nl-NL']}]"), self.leaf)

    def test_incomplete_and_contradictory_descriptions(self):
        cases = (None, self.labels["nl-NL"].replace("7980", "127"),
                 self.labels["nl-NL"].replace("verzinkt", "onbehandeld"),
                 "Compatibel met " + self.labels["nl-NL"])
        for description in cases:
            with self.subTest(description=description):
                self.assertIsNone(self.evaluate(description))


if __name__ == "__main__":
    unittest.main()
