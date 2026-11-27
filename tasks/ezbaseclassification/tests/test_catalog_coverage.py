"""Check evidence boundaries and the explicit pinned-catalog refresh path."""

import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from framework.methodology.state import digest, write_json
from hill_catalog_corroborated_title import CorroboratedTitle
from hill_catalog_inch_variant import refine
from hill_catalog_model_sweep import verify_catalog_diagnostic
from hill_catalog_section_group import SectionGroupAssortment
from hill_catalog_wide_coverage import CatalogAnchor
from hill_qualified_leaf_recall import reduced_evidence
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import AssortmentFields
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_ambiguity import ambiguous_literal
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import CaptionAgreement
from teacher import catalog_refresh


class CatalogCoverageTest(unittest.TestCase):
    def test_inch_refinement_keeps_reviews_and_requires_the_offered_same_family_variant(self):
        generic, sized, hex_socket, other_family = ("1/2/3/4", "1/2/3/5", "1/2/3/6", "1/2/9/8")
        paths = {
            generic: ("Tools", "Hand tools", "Impact sockets", "Impact socket set"),
            sized: ("Tools", "Hand tools", "Impact sockets", 'Impact socket set, 3/8"'),
            hex_socket: ("Tools", "Hand tools", "Impact sockets", 'Impact socket set, 3/8" hex'),
            other_family: ("Tools", "Hand tools", "Hex sockets", 'Impact socket set, 3/8"'),
        }
        catalog = SimpleNamespace(leaves=tuple(paths), languages=("en",), labels=lambda leaf, locale: paths[leaf])
        matcher = AssortmentFields(catalog, {"name"}, {"description"})
        description = "Department: Tools | Section: Hand tools | Product group: Impact sockets"
        evidence = f'Name: Impact socket set, 3/8" | {description}'
        self.assertEqual(refine(generic, paths, evidence, matcher, catalog), sized)
        self.assertIsNone(refine(None, paths, evidence, matcher, catalog))
        self.assertEqual(refine(generic, (generic,), evidence, matcher, catalog), generic)
        self.assertEqual(refine(generic, paths, evidence.split(" | ")[0], matcher, catalog), generic)
        self.assertEqual(refine(generic, paths, evidence.replace("group: Impact", "group: Hex"), matcher, catalog), generic)
        self.assertEqual(refine(generic, paths, evidence.replace('3/8"', '3/8" hex'), matcher, catalog), generic)

    def test_supplier_caption_prefers_corroboration_and_respects_specific_variants(self):
        agreement = SimpleNamespace(names={"articlename"}, descriptions={"description"}, items={
            "ladeblok": {"1/2/3/4"}, "ladeblok stationair": {"1/2/3/5"},
            "kast": {"5/6/7/8", "9/9/9/9"},
        })
        policy = CorroboratedTitle(agreement)
        header = "ArticleName: Ladeblok | SpecificationHeader: Ladeblok ABS wit"
        self.assertEqual(policy.match(f"{header} | Description: ladeblok, 10 laden"), "1/2/3/4")
        self.assertIsNone(policy.match(f"{header} | Description: ladeblok wit, stationair, 10 laden"))
        self.assertIsNone(policy.match(f"{header} | Description: losse lade voor ladeblok"))
        self.assertIsNone(policy.match("ArticleName: Kast | Description: Kast 60 cm | SpecificationHeader: Kast staal"))

    def test_section_and_group_require_one_official_department_and_corroborated_item(self):
        paths = {
            "1/2/3/4": ("Tools", "Measuring", "Indicators", "Stand"),
            "1/2/3/5": ("Tools", "Measuring", "Indicators", "Dial"),
            "5/6/7/8": ("Workshop", "Storage", "Cases", "Stand"),
            "9/6/7/8": ("Transport", "Storage", "Cases", "Stand"),
        }
        catalog = SimpleNamespace(leaves=tuple(paths), languages=("en",), labels=lambda leaf, locale: paths[leaf])
        matcher = SectionGroupAssortment(catalog, AssortmentFields(catalog, {"name"}, {"description"}))
        known = "Name: Stand | Section: Measuring | Product group: Indicators"
        self.assertEqual(matcher.match(known), "1/2/3/4")
        self.assertIsNone(matcher.match("Name: Stand | Section: Storage | Product group: Cases"))
        self.assertIsNone(matcher.match(f"{known} | Section: Storage"))
        self.assertIsNone(matcher.match(f"{known} | Department: Workshop"))
        self.assertIsNone(matcher.match("Name: Unknown | Section: Measuring | Product group: Indicators"))

    def test_catalog_diagnostic_keeps_positive_fit_and_sibling_exposure_distinct(self):
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            write_json(checkpoint / "training.json", {"events": [
                {"group": "1/2/3", "expected": "1/2/3/4", "answer": "A"},
                {"group": "1/2/3", "expected": "1/2/3/5", "answer": "X"},
            ]})
            fitted = {"group": "1/2/3", "expected": "1/2/3/4", "partition": "catalog conformance"}
            sibling = {**fitted, "expected": "1/2/3/5"}
            verify_catalog_diagnostic([fitted], checkpoint, True)
            verify_catalog_diagnostic([sibling], checkpoint, False)
            with self.assertRaisesRegex(ValueError, "fitting exposure"):
                verify_catalog_diagnostic([fitted], checkpoint, False)
            with self.assertRaisesRegex(ValueError, "fitting exposure"):
                verify_catalog_diagnostic([{**sibling, "group": "9/8/7"}], checkpoint, False)

    def test_literal_ambiguity_keeps_real_attributes_available_to_the_model(self):
        paths = ("1/2/3/4", "9/8/7/6")
        title_fields = {"name"}
        description_fields = {"description"}
        order_fields = {"ordered variant"}
        localized_titles = {"item description"}
        self.assertTrue(ambiguous_literal("Name: Case | Item description: Case",
                                          paths, title_fields, description_fields, order_fields, localized_titles))
        for evidence in ("Name: Case | Material: polymer", "Name: Case | Description: closed steel transport case",
                         "Name: Case | Description: Ordered variant: Case | Rated load: 80 kg"):
            self.assertFalse(ambiguous_literal(evidence, paths, title_fields, description_fields, order_fields,
                                               localized_titles))

    def test_caption_agreement_intersects_translated_paths_and_rejects_conflict(self):
        leaves = ("1/2/3/4", "1/2/3/5")
        names = {
            leaves[0]: {"en": ("A", "B", "C", "Spring clip"), "de": ("D", "E", "F", "Klammer")},
            leaves[1]: {"en": ("A", "B", "C", "Safety clip"), "de": ("D", "E", "F", "Klammer")},
        }
        catalog = SimpleNamespace(leaves=leaves, languages=("en", "de"), labels=lambda path, lang: names[path][lang])
        check = CaptionAgreement(catalog, {"name"}, {"description"})
        evidence = "Name: F | Bestellte Ausführung: Klammer | Sortiment: D / E / F"
        unspecific = check.inspect(evidence)
        self.assertEqual(unspecific.paths, leaves)
        self.assertIsNone(unspecific.corroborated)
        precise = check.inspect(f"{evidence} | Lieferantenspezifikation (en): A / B / C / Spring clip")
        self.assertEqual(precise.corroborated, leaves[0])
        conflicting = check.inspect(f"{evidence} | Lieferantenspezifikation (en): A / B / C / Other part")
        self.assertEqual(conflicting.reason, "translations disagree")

    def test_hierarchy_corroborates_a_unique_item_and_rejects_conflicting_items(self):
        paths = {"10/20/30/40": ("Fasteners", "Chemical anchors", "Installation tools", "Case"),
                 "11/21/31/41": ("Tools", "Hand tools", "Storage", "Case"),
                 "10/20/30/42": ("Fasteners", "Chemical anchors", "Installation tools", "Nozzle")}
        nodes = {"/".join(path.split("/")[:i + 1]): {"en": label}
                 for path, labels in paths.items() for i, label in enumerate(labels)}
        source = SimpleNamespace(leaves=tuple(paths), nodes=nodes,
                                 labels=lambda path, language: paths[path])
        anchor = CatalogAnchor(source, {"Name"}, {"Description"})
        assortment = "Assortment: Fasteners / Chemical anchors / Installation tools"
        self.assertEqual(anchor.match(f"Name: Case | {assortment}"), "10/20/30/40")
        self.assertEqual(anchor.match(f"Name: Installation tools | Description: Ordered variant: Case | {assortment}"),
                         "10/20/30/40")
        self.assertIsNone(anchor.match(f"Name: Nozzle | Description: Ordered variant: Case | {assortment}"))
        self.assertIsNone(anchor.match("Name: Case"))

    def test_removing_catalog_context_preserves_product_names_with_slashes(self):
        evidence = ("Name: Connector A / B / C / D | Description: Assortment: Branch / Section / Group"
                    " | Supplier specification (en): Branch / Section / Group / Item"
                    " | Specification: A / B / C / D")
        self.assertEqual(reduced_evidence(evidence),
                         "Name: Connector A / B / C / D | Specification: A / B / C / D")

    def test_explicit_pinning_records_changes_to_admitted_training_families(self):
        with TemporaryDirectory() as directory:
            workspace = Path(directory).resolve()
            pinned = workspace / "previous.json.gz"
            new = workspace / "latest.json.gz"
            base = {"languages": ["en"], "system": "EZ-base"}
            with gzip.open(pinned, "wt", encoding="utf-8") as out:
                json.dump({**base, "nodes": {"1/2/3/4": {"en": "Retired"}}}, out)
            with gzip.open(new, "wt", encoding="utf-8") as out:
                json.dump({**base, "nodes": {"1/2/5/4": {"en": "Moved"}}}, out)
            refresh = workspace / "latest.source.json"
            write_json(refresh, {"version": "latest", "snapshot": new.name, "snapshot_sha256": digest(new)})
            write_json(workspace / "guard.json", {"family_ids": ["1/2/5"]})
            write_json(workspace / "training.json", {"family_ids": ["1/2/3"]})
            source = {"version": "previous", "snapshot_sha256": digest(pinned)}
            state = {"datasets": {"million_training_exclusions": "guard.json",
                                  "catalog_expanded_training": "training.json"}}
            with (patch("teacher.ROOT", workspace), patch("teacher.TASK", workspace),
                  patch("teacher.CATALOG", pinned)):
                with self.assertRaisesRegex(ValueError, "needs review"):
                    catalog_refresh(refresh, source, state, False)
                result = catalog_refresh(refresh, source, state, True)
            comparison = result["comparison"]
            self.assertEqual(comparison["retained_experimental_version"], "previous")
            self.assertEqual(comparison["affected_training_families"], ["1/2/3"])
            self.assertEqual(comparison["protected_affected_families"], ["1/2/5"])
            self.assertEqual(comparison["added_paths"], ["1/2/5/4"])
            self.assertEqual(comparison["removed_paths"], ["1/2/3/4"])
