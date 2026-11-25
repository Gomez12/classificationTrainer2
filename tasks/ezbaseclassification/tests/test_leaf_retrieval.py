"""Check that retrieval experiments preserve the protected scopes and label identities."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hill_fit_leaf_retriever import distinct_families, hard_sibling, inventory, sibling_index
from hill_supplier_vocabulary import expanded_titles, replacement


class LeafRetrievalTest(unittest.TestCase):
    def test_fit_inventory_rejects_a_previously_protected_leaf(self):
        leaf = "1/2/3/4"
        article = {"id": "held-product", "expected": leaf, "group": "1/2/3"}
        catalog = SimpleNamespace(leaves=(leaf,))
        with patch("hill_fit_leaf_retriever.normalized_rows", return_value=iter((article,))):
            with self.assertRaisesRegex(ValueError, "Protected"):
                inventory(({},), set(), {leaf}, catalog, 4, set())

    def test_hard_negative_skips_equivalent_translated_catalog_captions(self):
        leaf, equivalent, sibling, outside = ("1/2/3/4", "1/2/3/5", "1/2/3/6", "1/2/7/8")
        catalog = SimpleNamespace(nodes={
            leaf: {"en": "Valve, brass", "fr": "Robinet, laiton"},
            equivalent: {"en": "Brass valve", "fr": "Robinet, laiton"},
            sibling: {"en": "Valve, steel", "fr": "Robinet, acier"},
            outside: {"en": "Valve, stainless steel", "fr": "Robinet, acier inoxydable"},
        })
        groups, captions = sibling_index(catalog, catalog.nodes, str.split)
        self.assertEqual(hard_sibling(leaf, groups, captions), sibling)

    def test_batch_keeps_one_catalog_family_per_contrastive_query(self):
        rows = {name: ((False, name.encode()), {"id": name, "group": family})
                for name, family in (("one", "A"), ("two", "A"), ("three", "B"), ("four", "B"))}
        batches = list(distinct_families(rows, 2))
        self.assertEqual(len(batches), 2)
        self.assertTrue(all({row["group"] for row in batch} == {"A", "B"} for batch in batches))

    def test_alias_probe_bounds_variants_and_preserves_query_context(self):
        self.assertEqual(replacement(("steel", "stand"), ("steel", "rack")), ("stand", "rack"))
        self.assertIsNone(replacement(("tall", "freestanding", "stand"), ("steel", "rack")))
        self.assertEqual(expanded_titles("Large steel stand 10x10", {"stand": "storage rack"}),
                         "large steel storage rack 10x10")
