import re
import unittest

from hill_numeric_followup_panels import complete_menu
from hill_numeric_margin_audit import classify_numeric
from hill_numeric_review_suggestions import offer_review_alternatives, review_suggestions_loss
from hill_numeric_selective import selective_loss, top_ten_loss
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

    def test_incomplete_menu_keeps_retrieval_order_before_catalog_completion(self):
        leaves = [f"1/2/3/{number}" for number in range(240)]
        primary = leaves[4:8]
        menus = {"reserved": primary, "hybrid_200": [primary[0], leaves[0]]}
        completed = complete_menu(menus, "reserved", {"1/2/3": leaves}, leaves, 17)
        self.assertEqual(completed[:5], [*primary, leaves[0]])
        self.assertEqual(len(set(completed)), 200)
        self.assertLessEqual(set(completed), set(leaves))
        self.assertEqual(menus["reserved"], primary)

    def test_top_ten_loss_compares_only_classes_and_supervises_siblings(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch is required for numerical training tests")
        scores = torch.linspace(0, 3, 201, requires_grad=True)
        settings = {"top_ten_target": 0.6, "sibling_target": 1.0}
        loss = top_ten_loss(torch, scores, 50, (48, 49), settings)
        loss.backward()
        self.assertEqual(scores.grad[0].item(), 0)
        self.assertLess(scores.grad[50].item(), 0)
        self.assertGreater(scores.grad[48].item(), 0)
        self.assertGreater(scores.grad[191].item(), 0)

    def test_positive_review_weight_only_separates_review_on_positive_labels(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch is required for numerical training tests")
        scores = torch.zeros(201, requires_grad=True)
        choices = torch.arange(201)
        settings = {"top_ten_target": 0.6, "sibling_target": 1.0, "class_over_review_target": 0.75,
                    "review_over_class_target": 1.0}
        balanced = {**settings, "positive_review_weight": 0.28}
        for target in (0, 100):
            ordinary, = torch.autograd.grad(selective_loss(torch, scores, choices, target, settings), scores)
            adjusted, = torch.autograd.grad(selective_loss(torch, scores, choices, target, balanced), scores)
            if target:
                self.assertGreater(adjusted[0].item(), ordinary[0].item())
            else:
                self.assertTrue(torch.equal(ordinary, adjusted))

    def test_review_training_includes_both_supported_variants_with_fixed_menu_width(self):
        paths = [f"1/2/3/{i}" for i in range(200)]
        supported = [paths[-1], "1/2/3/300"]
        result = offer_review_alternatives(paths, supported)
        self.assertEqual(len(set(result)), 200)
        self.assertEqual(result[:198], paths[:198])
        self.assertEqual(result[-2:], supported)

    def test_review_suggestion_loss_promotes_both_variants_independently_of_option_zero(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch is required for numerical training tests")
        scores = torch.linspace(0, 3, 201, requires_grad=True)
        review_suggestions_loss(torch, scores, [30, 200], 0.6).backward()
        self.assertEqual(scores.grad[0].item(), 0)
        self.assertLess(scores.grad[30].item(), 0)
        self.assertLess(scores.grad[200].item(), 0)

    def test_exact_choice_supervises_the_strongest_family_rival_and_review(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch is required for numerical training tests")
        scores = torch.zeros(201)
        scores[[20, 40]] = 2
        scores[50] = 4
        scores.requires_grad_()
        settings = {"exact_ranking": True, "sibling_target": 1.25, "class_over_review_target": 0.85}
        selective_loss(torch, scores, torch.arange(201), 90, settings, siblings=(40,)).backward()
        self.assertGreater(scores.grad[40].item(), scores.grad[20].item())
        self.assertGreater(scores.grad[0].item(), 0)
        self.assertLess(scores.grad[90].item(), 0)
