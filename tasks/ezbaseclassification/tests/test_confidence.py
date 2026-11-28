"""Check calibrated probabilities and profile compatibility without loading model weights."""

from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile
import unittest

from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence import (
    ConfidenceProfile,
    EVENT,
    load_profile,
)
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_features import log_odds
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_context import (
    CONTEXT_FEATURES,
    ConfidenceContext,
)
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_inline import InlineConfidenceContext
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_pasted_supplier import confidence_evidence


class ExampleCatalog:
    languages = ("en",)
    leaves = ("1/2/3/4", "5/6/7/8")
    nodes = {
        path: {"en": label} for path, label in (
            ("1", "Hardware"), ("1/2", "Machine parts"), ("1/2/3", "Bending machine accessories"),
            ("1/2/3/4", "Stop"), ("5", "Building equipment"), ("5/6", "Door fittings"),
            ("5/6/7", "Door bumpers"), ("5/6/7/8", "Stop"),
        )
    }

    def labels(self, leaf, language):
        parts = leaf.split("/")
        return [self.nodes["/".join(parts[:level])][language] for level in range(1, 5)]


class ConfidenceTests(unittest.TestCase):
    def setUp(self):
        self.model = {
            "feature_order": ["choice_log_odds"], "means": [2.0], "scales": [1.0],
            "coefficients": [1.0], "intercept": 0.0,
        }

    def test_probability_matches_stable_softmax_odds_and_calibration(self):
        odds = log_odds({"A": 102.0, "B": 100.0, "X": 99.0}, "A")
        self.assertAlmostEqual(odds, log_odds({"A": 2.0, "B": 0.0, "X": -1.0}, "A"))
        profile = ConfidenceProfile.from_dict("test", self.model)
        self.assertEqual(profile.probability([2.0]), 0.5)
        self.assertEqual(profile.probability([3.0]), 0.7311)
        self.assertIsNone(profile.probability([float("nan")]))
        bounded = ConfidenceProfile.from_dict("bounded", {**self.model, "standardized_limit": 1.0})
        self.assertEqual(bounded.probability([100.0]), 0.7311)

    def test_profile_requires_matching_payload_dependency_and_backend(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            prompt = root / "prompt"
            prompt.write_bytes(b"verified prompt")
            artifact = {
                "id": "test", "version": 1, "event": EVENT, "runtime": {"backend": "pytorch-cpu-float32"},
                "files": {prompt.name: sha256(prompt.read_bytes()).hexdigest()}, "profile": self.model,
            }
            profile = root / "profile.json"
            profile.write_text(json.dumps(artifact), encoding="utf-8")
            descriptor = {"path": profile.name, "sha256": sha256(profile.read_bytes()).hexdigest()}

            self.assertEqual(load_profile(root, descriptor, artifact["runtime"]).identifier, "test")
            self.assertIsNone(load_profile(root, descriptor, {"backend": "different"}))
            self.assertIsNone(load_profile(root, None, artifact["runtime"]))
            prompt.write_bytes(b"different prompt")
            self.assertIsNone(load_profile(root, descriptor, artifact["runtime"]))
            prompt.write_bytes(b"verified prompt")
            profile.write_text("{}", encoding="utf-8")
            self.assertIsNone(load_profile(root, descriptor, artifact["runtime"]))

    def test_invalid_scale_is_rejected(self):
        with self.assertRaises(ValueError):
            ConfidenceProfile.from_dict("test", {**self.model, "scales": [0.0]})

    def test_caption_collision_and_corroborated_supplied_item(self):
        context = ConfidenceContext(ExampleCatalog(), lambda text: re.findall(r"\w+", text.lower()),
                                    {"name"}, {"description"})
        ambiguous = dict(zip(CONTEXT_FEATURES, context.measure("Name: Stop", "1/2/3/4")))
        confirmed = dict(zip(CONTEXT_FEATURES, context.measure(
            "Name: Bending machine accessories | Ordered item: Stop | "
            "Product property Assortment: Hardware / Machine parts / Bending machine accessories", "1/2/3/4")))

        self.assertGreater(ambiguous["catalog_caption_aliases"], 0)
        self.assertEqual(ambiguous["typed_path_agreement"], 0)
        self.assertEqual(confirmed["parent_context_match"], 1.0)
        self.assertEqual(confirmed["typed_path_agreement"], 1.0)
        self.assertEqual(confirmed["explicit_supply_match"], 1.0)

    def test_pasted_hierarchy_disambiguates_the_same_caption_in_two_families(self):
        def terms(text):
            return re.findall(r"\w+", text.lower())

        catalog = ExampleCatalog()
        context = ConfidenceContext(catalog, terms, {"name"}, {"description"})
        inline = InlineConfidenceContext(catalog, terms, context.agreement)
        evidence = ("description: Sold per piece. Ordered item: Stop Brand: Example "
                    "Assortment: Hardware / Machine parts / Bending machine accessories")
        self.assertEqual(inline.measure(evidence, "1/2/3/4", {"stop", "piece", "sold"}), (1, 0, 0, 0))
        self.assertEqual(inline.measure(evidence, "5/6/7/8", {"stop", "piece", "sold"}), (0, 1, 0, 0))

    def test_pasted_supplier_identifiers_are_kept_out_of_descriptive_features(self):
        incomplete = "Description: Motorsteun Brand: Makita Motorsteun Type: 457468-5"
        described = "Description: Scharnierpen Brand: Example SpecificationHeader: Stalen pen Materiaal: staal"
        typed = "Description: Ordered item: Stop Brand: Example Assortment: Hardware / Machine parts / Bending machine accessories"
        self.assertEqual(confidence_evidence(incomplete, str.split), "Name: Motorsteun")
        self.assertEqual(confidence_evidence(described, str.split),
                         "Name: Scharnierpen | Description: Stalen pen | materiaal: staal")
        self.assertEqual(confidence_evidence(typed, str.split), typed)


if __name__ == "__main__":
    unittest.main()
