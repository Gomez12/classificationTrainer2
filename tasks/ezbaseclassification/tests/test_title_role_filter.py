"""Keep the title-reference filter scoped to unambiguous excluded clauses."""

from types import SimpleNamespace
import unittest

from hill_title_role_filter import TitleReferenceFilter


def normalized_name(value):
    return value.casefold().strip(" .")


def named_fields(evidence):
    return ({normalized_name(part.removeprefix("Name: "))
             for part in evidence.split(" | ") if part.startswith("Name: ")}, set())


class TitleRoleFilterTest(unittest.TestCase):
    def setUp(self):
        catalog = SimpleNamespace(
            leaves=("A", "B", "C"),
            nodes={
                "A": {"en": "Shelf"},
                "B": {"en": "Shelf divider"},
                "C": {"en": "Shelf"},
            },
        )
        self.filter = TitleReferenceFilter(catalog, named_fields, normalized_name)

    def test_removes_only_the_explicitly_excluded_sentence(self):
        for value in (
            "For reference only, not supplied: Shelf divider. Sold per unit.",
            "Sold per unit. For reference only, not supplied: Shelf divider.",
        ):
            with self.subTest(value=value):
                source = f"Name: Shelf | Description: {value} | Size: 20 mm"
                self.assertEqual(self.filter(source, ("A", "B")),
                                 "Name: Shelf | Description: Sold per unit. | Size: 20 mm")

    def test_preserves_ambiguous_or_contradictory_titles(self):
        for source, menu in (
            ("Name: Shelf | Description: Not supplied: Shelf divider.", ("A", "B", "C")),
            ("Name: Shelf | Description: Not supplied: Shelf.", ("A", "B")),
            ("Name: Shelf | Name: Shelf divider | Description: Not supplied: Shelf divider.", ("A", "B")),
            ("Name: Shelf | Delivered item: Shelf divider | Description: Not supplied: Shelf divider.", ("A", "B")),
        ):
            with self.subTest(source=source, menu=menu):
                self.assertEqual(self.filter(source, menu), source)

    def test_preserves_ordinary_compatibility_evidence(self):
        source = "Name: Shelf | Description: Compatible with Shelf divider."
        self.assertEqual(self.filter(source, ("A", "B")), source)
