"""Check that typed material probes preserve informative or overlapping evidence."""

from types import SimpleNamespace
import unittest

from hill_material_context import incompatible_supplied_materials, project_separate_variant
from hill_reviewed_material_panels import independent_materials


class MaterialContextTest(unittest.TestCase):
    def setUp(self):
        self.captions = {"1/2/3/4": "Blade grille, plastic", "1/2/3/5": "Blade grille, brass",
                         "1/2/3/6": "Blade grille, nylon"}
        self.catalog = SimpleNamespace(labels=lambda path, _locale: [self.captions[path]])
        self.menu = tuple(self.captions)

    def test_separate_variant_projection_preserves_mixed_description(self):
        supplied = "Name: Blade grille | Material: plastic"
        alternate = f"{supplied} | Description: Separate version, supplied separately: Blade grille, brass."
        self.assertEqual(project_separate_variant(alternate, self.menu, self.catalog, "en"), supplied)
        mixed = alternate + " The delivered grille includes fasteners."
        self.assertEqual(project_separate_variant(mixed, self.menu, self.catalog, "en"), mixed)
        equivalent = f"{supplied} | Description: Separate version, supplied separately: Blade grille, nylon."
        self.assertEqual(project_separate_variant(equivalent, self.menu, self.catalog, "en"), equivalent)

    def test_conflict_requires_distinct_material_choices_for_one_type(self):
        source = "Name: Blade grille | Material: plastic | Material: brass"
        self.assertTrue(incompatible_supplied_materials(source, self.menu, self.catalog, "en"))
        self.assertFalse(incompatible_supplied_materials(source, self.menu[:1], self.catalog, "en"))
        self.assertFalse(incompatible_supplied_materials(source.replace("brass", "nylon"),
                                                        self.menu, self.catalog, "en"))
        self.assertFalse(independent_materials("Nylon", "Polyamid"))
        self.assertFalse(independent_materials("Edelstahl", "V2A"))


if __name__ == "__main__":
    unittest.main()
