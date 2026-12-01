import unittest

from tasks.ezbaseclassification.deliverables.agenttrained.runtime.review_shortlist import ReviewShortlist


class LubricantCatalog:
    languages = ("nl-NL",)
    nodes = {
        path: {"nl-NL": label}
        for path, label in (
            ("6952", "Chemie"), ("6952/7460", "Smeermiddelen"),
            ("6952/7460/7463", "Oliën"), ("6952/7460/7463/7012", "Lossingsmiddel"),
            ("6952/7460/7463/7490", "Smeerolie"), ("6952/7460/7524", "Smeerspray"),
            ("6952/7460/7524/7532", "Smeerspray"), ("6952/6968", "Reinigingsmiddelen"),
        )
    }
    leaves = [path for path in nodes if path.count("/") == 3]

    def labels(self, leaf, language):
        parts = leaf.split("/")
        return [self.nodes["/".join(parts[:depth])][language] for depth in range(1, 5)]


class ReviewShortlistTests(unittest.TestCase):
    def setUp(self):
        self.shortlist = ReviewShortlist(LubricantCatalog(), {"Name"}, {"Description"})

    def test_explicit_oil_subject_supplies_only_supported_oil_and_spray_options(self):
        evidence = "Description: Kruipolie 250 ml | Name: Kruipolie | Kind: Smeermiddelen | Verpakking: Spuitbus"
        reason, paths = self.shortlist.proposals(evidence)
        self.assertEqual(reason, "penetrating oil with declared lubricant type")
        self.assertEqual(paths, ["6952/7460/7463/7012", "6952/7460/7463/7490", "6952/7460/7524/7532"])

    def test_bottled_oil_leaves_out_spray(self):
        evidence = "Name: Super kruipolie | Description: Super kruipolie 0,25 l | Kind: Smeermiddelen | Verpakking: Fles"
        _, paths = self.shortlist.proposals(evidence)
        self.assertEqual(paths, ["6952/7460/7463/7012", "6952/7460/7463/7490"])

    def test_unknown_type_and_compatibility_mentions_do_not_narrow_the_review(self):
        cases = (
            "Name: Kruipolie | Description: Kruipolie 250 ml",
            "Name: Kruipolie | Description: Kruipolie 250 ml | Kind: Reinigingsmiddelen",
            "Name: Kruipolie | Description: Losse spuitmond voor kruipolie | Kind: Smeermiddelen",
            "Name: Onderhoudsolie | Description: Ook te gebruiken als kruipolie | Kind: Smeermiddelen",
            "Name: Kruipolie | Description: Kruipolie 250 ml | Kind: Smeermiddelen | Kind: Toebehoren",
        )
        for evidence in cases:
            with self.subTest(evidence=evidence):
                self.assertEqual(self.shortlist.proposals(evidence), (None, []))


if __name__ == "__main__":
    unittest.main()
