"""Protect the narrow scope of exact assortment and sold-item field handling."""

from types import SimpleNamespace
import unittest

from hill_dutch_sold_item_query import sanitized
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import AssortmentFields
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_locale import CatalogChoiceLocale
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.supplied_fields import (
    EXCLUDED_ITEM_FIELDS,
    sold_item_projection,
    without_named_exclusions,
)


class SuppliedFieldsTest(unittest.TestCase):
    def test_named_exclusions_remove_only_the_explicit_complete_field(self):
        sold = "Name: Driver | Description: Supplied without battery"
        for locale, heading in EXCLUDED_ITEM_FIELDS.items():
            with self.subTest(locale=locale):
                excluded = f"{heading}: Battery"
                self.assertEqual(without_named_exclusions(f"{sold} | {excluded}", locale), sold)
                self.assertEqual(without_named_exclusions(excluded, locale), excluded)
                self.assertEqual(without_named_exclusions(f"{sold} | {heading}", locale), f"{sold} | {heading}")
                self.assertEqual(without_named_exclusions(f"{sold} | {excluded}", "und"), f"{sold} | {excluded}")

    def test_explicit_role_projection_keeps_original_title_and_other_properties(self):
        original = ("Name: Valves | Description: For reference only, not supplied: Brass valve. Supplied item: Steel valve."
                    " | Material: Steel")
        clean, projected, reason, excluded = sold_item_projection(original, {"name"}, {"description"})
        self.assertEqual(reason, "explicit supplied and excluded roles")
        self.assertIn("Brass valve", excluded)
        self.assertEqual(clean, "Description: Steel valve | Name: Valves | Material: Steel")
        self.assertEqual(projected, "Name: Steel valve | Name: Valves | Material: Steel")

    def test_ordinary_negative_phrases_and_conflicting_titles_are_preserved(self):
        for text in ("Name: Lock supplied without handle | Description: Without a handle",
                     "Name: Case | Name: Tool | Description: For reference only, not supplied: Tool. Supplied item: Case."):
            with self.subTest(text=text):
                self.assertEqual(sold_item_projection(text, {"name"}, {"description"}),
                                 (text, text, "unchanged", None))

    def test_distributed_fields_limit_identical_foreign_aliases_to_the_typed_locale(self):
        left, right = "1/2/3/4", "1/2/3/5"
        captions = {
            left: {"nl-NL": ("Machines", "Stationair", "Zetbanken", "Kantbank"),
                   "de": ("Maschinen", "Stationär", "Kantbänke", "Kantbank")},
            right: {"nl-NL": ("Machines", "Stationair", "Zetbanken", "Zetbank"),
                    "de": ("Maschinen", "Stationär", "Kantbänke", "Kantbank")},
        }
        catalog = SimpleNamespace(leaves=tuple(captions), languages=("nl-NL", "de"),
                                 labels=lambda path, locale: captions[path][locale])
        matcher = AssortmentFields(catalog, {"name"}, {"description"})
        dutch = "Name: Kantbank | Afdeling: Machines | Rubriek: Stationair | Artikelgroep: Zetbanken"
        german = "Name: Kantbank | Abteilung: Maschinen | Rubrik: Stationär | Artikelgruppe: Kantbänke"
        self.assertEqual(matcher.match(dutch), left)
        self.assertIsNone(matcher.match(german))
        self.assertIsNone(matcher.match(f"{dutch} | Afdeling: Other"))

    def test_generated_queries_cannot_add_numbers_absent_from_the_record(self):
        self.assertEqual(sanitized("Boor 12 mm", "Name: Boor | Diameter: 12 mm"), ("Boor 12 mm", "valid phrase"))
        self.assertEqual(sanitized("Boor 14 mm", "Name: Boor | Diameter: 12 mm"), (None, "unguarded number"))

    def test_choice_locale_requires_known_consistent_typed_hierarchy(self):
        catalog = SimpleNamespace(languages=("de",), nodes={
            "1": {"de": "Geräte"}, "1/2": {"de": "Stationäre Maschinen"}, "1/2/3": {"de": "Kantbänke"},
        })
        resolver = CatalogChoiceLocale(catalog)
        evidence = "Name: Kantbank | Abteilung: Geräte | Rubrik: Stationäre Maschinen | Artikelgruppe: Kantbänke"
        self.assertEqual(resolver.match(evidence), "de")
        self.assertIsNone(resolver.match("Name: Kantbank | Abteilung: Geräte | Artikelgruppe: Kantbänke"))
        self.assertIsNone(resolver.match(evidence.replace("Kantbänke", "Others")))
        self.assertIsNone(resolver.match(f"{evidence} | Department: Tools"))
