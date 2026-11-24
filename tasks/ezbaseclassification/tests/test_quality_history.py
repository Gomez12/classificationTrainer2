"""Keep dashboard deltas tied to the right reference and sample."""

import unittest

from quality_history import assessment, comparison_table, panel_measurements


def metrics(correct, wrong, *, records=289):
    return {
        "records": records, "eligible": records, "correct": correct,
        "wrong": wrong, "controls": 0, "reviewed": 0,
    }


class QualityHistoryTest(unittest.TestCase):
    def test_training_branch_compares_with_its_incumbent(self):
        panel = {"compare_to": {"Retrained": "Selected"}}
        measurements = {
            "Original": metrics(203, 56),
            "Selected": metrics(211, 31),
            "Retrained": metrics(186, 36),
        }
        table = comparison_table(panel, measurements, "Original")
        self.assertIn("Improved · vs Original", table)
        self.assertIn("+2.8 pp (+8)", table)
        self.assertIn("Regressed · vs Selected", table)
        self.assertIn("−8.7 pp (−25)", table)

    def test_missing_named_reference_omits_delta(self):
        panel = {"compare_to": {"Retrained": "Selected"}}
        measurements = {"Original": metrics(203, 56), "Retrained": metrics(186, 36)}
        table = comparison_table(panel, measurements, "Original")
        self.assertIn("Awaiting reference · Selected", table)
        self.assertNotIn("pp", table)

    def test_wrong_reduction_with_fewer_exact_labels_is_a_tradeoff(self):
        self.assertEqual(assessment(-8, -46, 0), ("Trade-off", "mixed"))

    def test_measurement_deltas_require_consistent_sample_sizes(self):
        panel = {"title": "Supplier products", "runs": [
            {"id": "run", "panel": "supplier", "versions": {"base": "Original", "test": "Retrained"}},
        ]}
        runs = {"run": {"review": True, "scores": {"supplier": {
            "base": metrics(203, 56), "test": metrics(186, 36, records=381),
        }}}}
        with self.assertRaisesRegex(ValueError, "different evaluation samples"):
            panel_measurements(panel, runs)
