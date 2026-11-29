"""Check the scope of the preview's sold-subject review condition."""

import re
import sys
from types import SimpleNamespace
import unittest

from teacher import RELEASE

sys.path.insert(0, str(RELEASE))

from tasks.ezbaseclassification.deliverables.agenttrained.runtime.sold_subject import SoldSubjectEvidence


class SoldSubjectTests(unittest.TestCase):
    def setUp(self):
        catalog = SimpleNamespace(nodes={
            "radio": {"en": "Portable radio", "nl-NL": "Portofoon"},
            "sign": {"en": "Warning sign"},
            "underlay": {"fr": "Sous-couche", "nl-NL": "Ondervloer"},
        })
        self.subject = SoldSubjectEvidence(catalog, lambda text: re.findall(r"\w+", text.casefold()))

    def test_conflicting_physical_marker_refers_the_depicted_equipment(self):
        caption = "Name: Sticker Portable radio | Description: Portable radio"
        material = f"{caption} | Material: Vinyl sticker"
        self.assertFalse(self.subject.contradicts(caption, caption, "radio"))
        self.assertTrue(self.subject.contradicts(material, material, "radio"))

    def test_exact_sign_class_is_retained(self):
        evidence = "Name: Sticker Warning sign | Description: Warning sign | Material: Vinyl sticker"
        self.assertFalse(self.subject.contradicts(evidence, evidence, "sign"))

    def test_specification_role_does_not_extend_into_the_next_sentence(self):
        specification = "Name: Article en stock | Specification 1: "
        later = f"{specification}Support pour la pose au mur. Le produit livré est Sous-couche."
        host = f"{specification}Support pour Sous-couche. Vendu séparément par pièce."
        self.assertFalse(self.subject.contradicts(later, later, "underlay"))
        self.assertTrue(self.subject.contradicts(host, host, "underlay"))


if __name__ == "__main__":
    unittest.main()
