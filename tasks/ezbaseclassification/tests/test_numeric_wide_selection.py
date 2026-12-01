import re
import unittest

from hill_numeric_margin_audit import classify_numeric
from hill_numeric_suffix import tree_prompt


class CatalogFixture:
    def language(self, requested):
        return requested

    def labels(self, path, language):
        first, second, third, leaf = path.split("/")
        return [f"Division {first}", f"Section {second}", f"Family {third}", f"Leaf {leaf}"]


class WideNumericSelectionTests(unittest.TestCase):
    def test_numeric_tree_keeps_every_id_and_context_in_one_prompt(self):
        paths = [f"1/2/{number % 10}/{number}" for number in range(1, 201)]
        messages = tree_prompt(CatalogFixture(), "Specific product", "en", paths)
        body = messages[-1]["content"]
        choices = re.findall(r"^(\d+) Leaf (\d+)$", body, re.MULTILINE)
        self.assertEqual(len(messages), 2)
        self.assertEqual(len(choices), 200)
        self.assertEqual(set(choices), {(str(i), str(i)) for i in range(1, 201)})
        self.assertEqual(body.count("# Division 1"), 1)
        self.assertEqual(body.count("### Family "), 10)

    def test_lowering_review_threshold_preserves_sibling_margin(self):
        paths = ["1/2/3/4", "1/2/3/5"]
        self.assertEqual(classify_numeric(paths, [8, 7.8, 5], 0.75, -1), paths[0])
        self.assertIsNone(classify_numeric(paths, [8, 7.8, 7.4], 0.75, -1))
        self.assertIsNone(classify_numeric(paths, [8, 7.8, 5], 0.75, 0.75))
