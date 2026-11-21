"""Test the standalone review scope and preserve ordinary part evidence."""

from pathlib import Path
import unittest

from runtime.classifier import Classifier
from runtime.explicit_compatibility_review import ExplicitCompatibilityReview
from runtime.ingest import safe_parse


BUNDLE = Path(__file__).resolve().parents[1]


class ExplicitCompatibilityTests(unittest.TestCase):
    def product(self, data):
        return next(safe_parse(data, "product.json", ".json"))

    def test_unknown_delivery_is_reviewed_before_model_initialization(self):
        product = self.product(b'{"SKU":"UNKNOWN-1","Description":"The supplied article remains unspecified. '
                               b'The workshop model is listed solely for compatibility.",'
                               b'"Compatibility":"Pressure gauge"}')
        classifier = Classifier(BUNDLE)
        result, trace = classifier.classify(product)
        item, = result["Classification"]
        self.assertEqual((result["ProductId"], item["Status"]), ("UNKNOWN-1", "needs_review"))
        self.assertEqual(item["Reason"], {"Code": "insufficient_information"})
        self.assertIsNone(item["EzBaseClassification"])
        self.assertIsNone(classifier.model)
        self.assertEqual(trace["candidates"], [])

    def test_explicit_part_and_nondelivery_certainty_use_the_original_path(self):
        rule = ExplicitCompatibilityReview()
        described = self.product(b'{"SKU":"PART-1","Description":"The supplied item is a brass mounting ring. '
                                  b'The listed host is only for compatibility.","Compatibility":"Pressure gauge"}')
        unknown_without_field = self.product(b'{"SKU":"PART-2","Description":"The supplied item is unspecified."}')
        self.assertIsNone(rule.choose(described))
        self.assertIsNone(rule.choose(unknown_without_field))


if __name__ == "__main__":
    unittest.main()
