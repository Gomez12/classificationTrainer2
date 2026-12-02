"""Check the expanded menus and source/label separation."""

from io import BytesIO
import unittest

from runtime.decisions import (CHOICES, CLASS_LIMIT, FEATURE_LIMIT, MAX_CLASS_LIMIT, ClassSearch,
                               class_prompt, feature_options, feature_prompt)
from runtime.dense import widen_rankings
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
