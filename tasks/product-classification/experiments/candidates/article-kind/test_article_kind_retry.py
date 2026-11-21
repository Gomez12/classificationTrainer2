"""Check article-kind scope and preserve an earlier valid output."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from runtime.article_kind_reserve import ArticleKindReserve
from runtime.article_kind_retry import ArticleKindRetry


def decision(status, code=None, path=None):
    detail = {f"Classification{level}Id": value for level, value in enumerate(path.split("/"), 1)} if path else None
    return {"Classification": [{"Status": status, "Reason": {"Code": code} if code else None,
                                "EzBaseClassification": detail}]}


class KindRetryTests(TestCase):
    def setUp(self):
        self.options = [f"1/2/3/{number}" for number in range(4, 12)]
        self.offered = "1/2/8/9"
        self.diagnostics = {"candidates": self.options, "seconds": 1.0, "model_seconds": 0.8, "margin": 0.1}
        self.input = SimpleNamespace(evidence="Name: Magnetic tray | Description: Tray with magnet | Kind: Magnetic trays")
        self.classifier = SimpleNamespace(search=object(), _classify_once=Mock())
        self.retry = ArticleKindRetry()
        ranking = [(leaf, 2.0) for leaf in [*self.options, self.offered]]
        self.retry.search = SimpleNamespace(lexical=self.classifier.search, retrieve_product=Mock(return_value=ranking))

    def test_issued_classification_never_repeats(self):
        output = decision("classified", path=self.options[0])
        self.assertEqual(self.retry.retry(self.classifier, self.input, "nl-NL", output, self.diagnostics),
                         (output, self.diagnostics))
        self.classifier._classify_once.assert_not_called()

    def test_only_new_model_supported_leaf_can_replace_the_review(self):
        review = decision("needs_review", "no_supported_candidate")
        for selected in (self.options[0], self.offered):
            output = decision("classified", path=selected)
            self.classifier._classify_once.return_value = (output, {**self.diagnostics, "model_seconds": 0.5})
            actual, details = self.retry.retry(self.classifier, self.input, "nl-NL", review, self.diagnostics)
            self.assertEqual(actual, output if selected == self.offered else review)
            self.assertEqual(details["model_seconds"], 1.3)

    def test_complete_role_does_not_approve_a_material_variant(self):
        labels = {"1/2/3/4": {"fr": "Poignée de porte, acier"}, "1/2/3/5": {"nl-NL": "Paleerijzer"}}
        search = ArticleKindReserve(SimpleNamespace(leaves=(), nodes=labels), object(), "article_kind_identity")
        self.assertFalse(search.supported("1/2/3/4", frozenset({"poignee", "porte"}), frozenset({"poignee", "porte"})))
        self.assertTrue(search.supported("1/2/3/5", frozenset({"paleerijzer"}), frozenset({"paleerijzers"})))
