"""Exercise supplied rated lock evidence against the published catalog."""

import json
from pathlib import Path
from unittest import TestCase

from runtime.catalog import Catalog
from runtime.ingest import normalized
from runtime.mortise_lock_search import MortiseLockEvidence


BUNDLE = Path(__file__).resolve().parents[1]


class RatedMortiseTests(TestCase):
    @classmethod
    def setUpClass(cls):
        manifest = json.loads((BUNDLE / "manifest.json").read_text())
        cls.selector = MortiseLockEvidence(Catalog(BUNDLE / manifest["catalog"]["path"]), require_rating=True)

    def choice(self, name, description, **fields):
        return self.selector.choose(normalized({"ProductId": "LOCK-FIXTURE", "Language": "nl-NL",
                                                "ArticleName": name, "Description": description, **fields},
                                               "synthetic.json", "record:1"))

    def test_explicit_complete_two_star_variant(self):
        leaf = self.choice("SKG** veiligheidsslot", "Cilinderinsteekslot met dag- en nachtslot", Keurmerk="SKG2")
        self.assertEqual(leaf, "2508/3293/3355/3357")

    def test_separate_geometry_and_packaging_can_corroborate_full_scope(self):
        leaf = self.choice("SKG1 veiligheidscilinderslot met voorplaat", "Veiligheidsslot met rechthoekige voorplaat",
                           Hartafstand="55 mm", SpecificationHeader="De doornmaat is 50,5 mm. Dagschoot en nachtschoot.",
                           **{"Wat zit er in de verpakking": "Veiligheidsslot en montageonderdelen"})
        self.assertEqual(leaf, "2508/3293/3350/3351")

    def test_host_grade_and_conflicting_claims_do_not_create_a_nomination(self):
        self.assertIsNone(self.choice("Sluitplaat SKG2", "Losse plaat voor veiligheidsslot SKG3", Keurmerk="SKG2"))
        self.assertIsNone(self.choice("SKG** veiligheidsslot", "Cilinderinsteekslot dag- en nachtslot", Keurmerk="SKG3"))

    def test_ungraded_and_competing_mechanisms_are_protected(self):
        for title, description, fields in (
            ("Insteekslot centraalslot", "Profielcilinder", {"SpecificationHeader": "Dagschoot en nachtschoot"}),
            ("SKG2 Insteekslot PC loopslot", "Dag- en nachtslot. De variant is onbeslist.",
             {"Keurmerk": "SKG**", "Uitvoering": "Loopslot of dag- en nachtslot"}),
        ):
            self.assertIsNone(self.choice(title, description, **fields))
