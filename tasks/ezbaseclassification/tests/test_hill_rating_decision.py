"""Keep technical ratings tied to explicit evidence about the supplied article."""

import unittest

from hill_rating_decision import explicit_rating


class ExplicitRatingTests(unittest.TestCase):
    def test_star_count_and_named_rating_field(self):
        self.assertEqual(3, explicit_rating("Name: Cilinder SKG***"))
        self.assertEqual(2, explicit_rating("Name: Sluitkom | Product property SKG: **"))
        self.assertEqual(3, explicit_rating("Description: SKG 3 étoiles"))
        self.assertEqual(2, explicit_rating("Keurmerk: SKG®** SKG® V"))
        self.assertEqual(3, explicit_rating("Description: VH SCHARNIER/SKG3/EAN"))
        self.assertEqual(2, explicit_rating("SKG: SKG 2"))

    def test_unsupported_rating_is_unresolved(self):
        for evidence in (
            "Name: Cilinder zonder SKG***",
            "Description: Montagehulp, geschikt voor cilinder SKG***",
            "Name: Cilinder SKG** | Description: Cilinder SKG***",
            "Name: Cilinder | Compatibility: SKG***",
            "Name: Cilinder SKG 2 stuks",
        ):
            with self.subTest(evidence=evidence):
                self.assertIsNone(explicit_rating(evidence))
