"""Check the expanded menus and source/label separation."""

from io import BytesIO
import unittest

from runtime.class_names import localized_catalogs
from runtime.decisions import (CHOICES, CLASS_LIMIT, FEATURE_LIMIT, MAX_CLASS_LIMIT, ClassSearch,
                               class_prompt, feature_options, feature_prompt, numeric_options)
from runtime.dense import widen_rankings
from runtime.feature_evidence import axis_values, product_evidence
from runtime.feature_witness import value_supported
from runtime.infer import blend_ranked_classes
from runtime.sources import explicit_source_locale, product_rows, webshop_rows


class ChoiceContractTest(unittest.TestCase):
    def test_class_limit(self):
        classes = {f"EC{i:06d}": {"labels": {"EN": f"Bracket variant {i}"}, "synonyms": []}
                   for i in range(130)}
        catalog = {"Class": classes}
        search = ClassSearch({"10.0": catalog}, [])
        menu = search.lookup("10.0", "Bracket")
        self.assertEqual(len(set(menu)), CLASS_LIMIT)
        self.assertIn("064: Bracket", class_prompt(catalog, "10.0", "Bracket", menu, "en"))

    def test_wide_menu_retains_all_original_candidates(self):
        codes = [f"EC{i:06d}" for i in range(MAX_CLASS_LIMIT)]
        classes = {code: {"labels": {"EN": f"Bracket variant {i}"}} for i, code in enumerate(codes)}
        baseline = codes[:CLASS_LIMIT]
        menu = widen_rankings(baseline, list(reversed(codes)), codes, MAX_CLASS_LIMIT)
        self.assertEqual(menu[:CLASS_LIMIT], baseline)
        self.assertEqual(len(set(menu)), MAX_CLASS_LIMIT)
        self.assertIn("256: Bracket variant", class_prompt({"Class": classes}, "10.0", "Bracket", menu, "en"))

    def test_localized_names_leave_canonical_catalog_unchanged(self):
        entry = {"labels": {"EN": "Busbar"}, "features": {}}
        catalog = {"10.0": {"Class": {"EC001522": entry}}}
        prompt_catalog = localized_catalogs(catalog, {"EC001522": {"caption": "Sammelschiene"}})["10.0"]
        self.assertEqual(entry["labels"], {"EN": "Busbar"})
        self.assertIn("001: Sammelschiene (Busbar)",
                      class_prompt(prompt_catalog, "10.0", "Kupferschiene", ["EC001522"], "de"))

    def test_ranker_preserves_prefix_and_can_add_a_tail_class(self):
        menu = [f"EC{i:06d}" for i in range(MAX_CLASS_LIMIT)]
        scores = {code: 0.0 for code in menu}
        scores[menu[140]] = 25.0
        chosen = blend_ranked_classes(menu, scores, prefix=32, width=CLASS_LIMIT, prior=.35)
        self.assertEqual(chosen[:32], menu[:32])
        self.assertEqual(len(set(chosen)), CLASS_LIMIT)
        self.assertIn(menu[140], chosen)

    def test_feature_limit(self):
        values = {f"EV{i:06d}": {"labels": {"EN": f"Compound grade {i}"}} for i in range(150)}
        catalog = {"Class": {"EC000001": {"labels": {"EN": "Panel"}}},
                   "Feature": {"EF000001": {"labels": {"EN": "Finish"}, "type": "Alphanumeric"}},
                   "Value": values}
        evidence = "Finish: Compound grade 149"
        candidates = feature_options(catalog, {"values": list(values)}, "Alphanumeric", evidence, "en")
        self.assertEqual(len(candidates), FEATURE_LIMIT)
        self.assertEqual(candidates[0][0], "EV000149")
        self.assertEqual(len(set(CHOICES)), FEATURE_LIMIT)
        self.assertIn("128: Compound grade", feature_prompt(catalog, "10.0", evidence, "EC000001",
                                                            "EF000001", candidates, "en"))

    def test_optional_numeric_parsing_keeps_both_dimensions_and_range_bounds(self):
        catalog = {"Unit": {"mm": {"symbols": {"EN": "mm"}}, "pct": {"symbols": {"EN": "%"}}}}
        dimensions = {value for value, _ in numeric_options(catalog, "mm", "Numeric", "Plate 82×36mm",
                                                            expanded=True)}
        bounds = {value for value, _ in numeric_options(catalog, "pct", "Numeric", "Setting 12–48 %",
                                                        expanded=True)}
        self.assertEqual(dimensions, {82.0, 36.0})
        self.assertEqual(bounds, {12.0, 48.0})
        self.assertEqual(numeric_options(catalog, "mm", "Numeric", "Plate 82×36mm"), [(36.0, "36mm")])

    def test_bmecat_labels_do_not_become_evidence(self):
        xml = b"""<BMECAT><T_NEW_CATALOG><PRODUCT><SUPPLIER_PID>00017</SUPPLIER_PID>
        <PRODUCT_DETAILS><DESCRIPTION_SHORT>Cap for cable gland</DESCRIPTION_SHORT></PRODUCT_DETAILS>
        <PRODUCT_FEATURES><REFERENCE_FEATURE_SYSTEM_NAME>ETIM-10.0</REFERENCE_FEATURE_SYSTEM_NAME>
        <REFERENCE_FEATURE_GROUP_ID>EC000032</REFERENCE_FEATURE_GROUP_ID></PRODUCT_FEATURES>
        </PRODUCT></T_NEW_CATALOG></BMECAT>"""
        row, = product_rows(BytesIO(xml), "catalog.xml", {})
        self.assertEqual(row["product_id"], "00017")
        self.assertEqual(row["annotations"][0][:2], ("ETIM-10.0", "EC000032"))
        self.assertNotIn("EC000032", next(iter(row["evidence"].values())))

    def test_product_axes_ignore_packaging_and_separately_available_items(self):
        snippets = list(product_evidence(
            "Bauteil LxBxH 80 × 37 × 12 mm. Versandkarton LxBxH 120 × 52 × 19 mm. "
            "Deckel LxBxH 87 × 42 × 14 mm separat erhältlich.", strict=True))
        self.assertEqual(axis_values(snippets),
                         {"EF001438": ["80 mm"], "EF000008": ["37 mm"], "EF000040": ["12 mm"]})

    def test_witness_rejects_a_range_for_a_different_field(self):
        code = "EF007789"
        catalog = {"Unit": {"mm": {"symbols": {"EN": "mm"}}},
                   "Feature": {code: {"type": "Range", "labels": {"EN": "For wall thickness"}}}}
        cls = {"features": {code: {"unit": "mm"}}}
        evidence = "Kabelverschraubung für Kabel Ø 9–14 mm. Wandstärke: 3–5 mm."
        self.assertTrue(value_supported(catalog, cls, code, "de", evidence, [3., 5.]))
        self.assertFalse(value_supported(catalog, cls, code, "de", evidence, [9., 14.]))

    def test_locale_suffix_in_table_filename(self):
        self.assertEqual(explicit_source_locale("price-list-de.csv"), "de")

    def test_webshop_named_property(self):
        xml = b"""<Webshop language="1043"><ArticleGroup id="g"><Name>Popnagels</Name>
        <ArticleTableHeader headerId="1"><Name>Diameter</Name></ArticleTableHeader>
        <Articles><Article><ArticleNumber>001</ArticleNumber><Description>Aluminium</Description>
        <SupplierProperties><Property header="1"><Value>4 mm</Value></Property></SupplierProperties>
        </Article></Articles></ArticleGroup></Webshop>"""
        row, = webshop_rows(BytesIO(xml), "catalog.xml", {})
        self.assertEqual(row["product_id"], "001")
        self.assertIn("Diameter: 4 mm", row["evidence"]["nl"])


if __name__ == "__main__":
    unittest.main()
