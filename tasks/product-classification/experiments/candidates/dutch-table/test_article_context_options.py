"""Verify article-scoped model evidence and explicit review decisions."""

import json
from types import SimpleNamespace
from unittest import TestCase

from runtime.article_context_options import ArticleContextOptions
from runtime.unresolved_supply_review import UnresolvedSupplyReview
from runtime.unresolved_variant_review import UnresolvedVariantReview


SERIES = " | SpecificationHeader: illustrated alternative"


class ModelRecorder:
    def choose(self, messages, count):
        self.messages, self.count = messages, count
        return {"A": 1.0, "X": 0.0}, 0.0


class ArticleContextTests(TestCase):
    def test_model_keeps_ordered_catalog_options_and_article_evidence(self):
        model = ModelRecorder()
        selector = ArticleContextOptions(model)
        articles = "Name: coupling | Description: Actual brass fitting"
        options = [{"option": "A", "dutch": ["Messing koppeling"]}]
        messages = [{"role": "system", "content": "Instructions"},
                    {"role": "user", "content": json.dumps({"product": articles + SERIES, "options": options})}]
        selector.choose(messages, 1)
        self.assertEqual(model.messages[0], messages[0])
        self.assertEqual(json.loads(model.messages[1]["content"]), {"product": articles, "options": options})
        self.assertTrue(selector.applied)

    def test_unstructured_evidence_keeps_the_original_model_request(self):
        model = ModelRecorder()
        selector = ArticleContextOptions(model)
        messages = [{"role": "system", "content": "Instructions"},
                    {"role": "user", "content": '{"product":"steel plate","options":[{"option":"A"}]}'}]
        selector.choose(messages, 1)
        self.assertEqual(model.messages, messages)
        self.assertFalse(selector.applied)

    def test_unconfirmed_supply_and_variant_conflict_are_distinct(self):
        supply, variant = UnresolvedSupplyReview(), UnresolvedVariantReview()
        first = SimpleNamespace(reason=None, evidence=
                                "Name: Bestellung | Description: Der gelieferte Artikel ist nicht bestätigt." + SERIES)
        second = SimpleNamespace(reason=None, evidence=
                                 "Name: Fitting | Description: Two files list distinct variants. "
                                 "The final selection is unrecorded." + SERIES)
        confirmed = SimpleNamespace(reason=None, evidence=
                                    "Name: Fitting | Description: Two files list distinct variants. "
                                    "The final selection is confirmed as brass." + SERIES)
        self.assertEqual(supply.choose(first), "insufficient_information")
        self.assertEqual(variant.choose(second), "ambiguous_product")
        self.assertIsNone(supply.choose(confirmed))
        self.assertIsNone(variant.choose(confirmed))
