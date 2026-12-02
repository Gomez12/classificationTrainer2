"""Check the expanded menus and source/label separation."""

from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import unittest

from runtime.class_names import localized_catalogs
from runtime.decisions import (CHOICES, CLASS_LIMIT, FEATURE_LIMIT, MAX_CLASS_LIMIT, ClassSearch,
                               class_prompt, feature_options, feature_prompt, numeric_options)
from runtime.dense import widen_rankings
from runtime.epbd import epbd_records, feature_text
from runtime.feature_evidence import axis_values, product_evidence
from runtime.feature_witness import value_supported
from runtime.hrv import bypass_feature, combine_role, declared_features, eligible_pair
from runtime.infer import blend_ranked_classes
from runtime.pdf_products import knipex_rows, wurth_metric_bolt_rows
from runtime.sources import explicit_source_locale, product_rows, webshop_rows


class ChoiceContractTest(unittest.TestCase):
    def test_heat_recovery_scope_requires_workbook_category_and_both_classes(self):
        product = {"group_id": "epbd:fixture", "source": "fixture.xlsx!4-4"}
        category = "Groupe de ventilation double avec récupération de chaleur"
        catalog = {"Class": {"EC011285": {}, "EC011286": {}}}
        self.assertEqual(eligible_pair(product, "fr", category + " | Unit", catalog), ("EC011285", "EC011286"))
        self.assertFalse(eligible_pair(product, "fr", "Ventilateur à flux simple", catalog))
        self.assertFalse(eligible_pair(product, "fr", category, {"Class": {"EC011285": {}}}))
        self.assertFalse(eligible_pair({**product, "source": "fixture.xlsx!4-5"}, "fr", category, catalog))

    def test_heat_recovery_bypass_preserves_explicit_absence(self):
        self.assertEqual(bypass_feature("Unit | Zomer by-pass: No by-pass", "nl"), {"EF022201": False})
        self.assertEqual(bypass_feature("Unit | By-pass été: Incomplete", "fr"), {"EF022201": True})
        self.assertEqual(bypass_feature("Unit | Zomer by-pass: Complete | Zomer by-pass: No by-pass", "nl"), {})

    def test_heat_recovery_profile_preserves_verifier_when_power_is_missing(self):
        profile = {"weights": [1.0, 0.0, 0.0, 0.0], "semantic_weight": 0.15}
        evidence = "Category | Unit | Brand | Débit 1: 500 m³/h | Rendement 1: 80 %"
        self.assertEqual(combine_role(evidence, "EC011285", 2.0, profile), ("EC011285", 2.0))
        evidence += " | Puissance max. ventilateur 1: 160 W"
        self.assertEqual(combine_role(evidence, "EC011285", 2.0, profile), ("EC011286", 0.7))

    def test_legacy_motor_requires_two_consistent_declarations(self):
        policy = {"legacy_motor_feature": True}
        product = "Category | Unit | Brand | "
        self.assertEqual(declared_features(product + "Motortype 1: DC | Motortype 2: DC", "nl", policy),
                         {"EF022074": True})
        self.assertEqual(declared_features(product + "Type moteur 1: AC | Type moteur 2: CA", "fr", policy),
                         {"EF022074": False})
        self.assertEqual(declared_features(product + "Motortype 1: DC | Motortype 2: AC", "nl", policy), {})
        self.assertEqual(declared_features(product + "Motortype 1: DC", "nl", policy), {})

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

    def test_bilingual_epbd_evidence_keeps_source_identifier(self):
        from openpyxl import Workbook

        book = Workbook()
        for language, sheet_name, caption in (
            ("fr", "Classification (FR)", "Ventilation double flux"),
            ("nl", "Classificatie (NL)", "Balansventilatie"),
        ):
            sheet = book.create_sheet(sheet_name)
            sheet.append([None])
            sheet.append([None, "Code", language])
            sheet.append([None, "4.4.2", caption])
        product = book.create_sheet("4-4")
        product.append(["Marque", "Nom du produit", "ID_produit", "Classification produit",
                        "Débit", "Rendement", "Débit en position ouverte"])
        product.append(["Merk", "Productnaam", "Product_ID ", "Product classificatie",
                        "Debiet", "Rendement", "Debiet in geopende stand"])
        product.append([None, None, None, None, None, None, "L0,2Pa"])
        product.append([None, None, None, None, "m³/h", "%", "(m)"])
        product.append(["Supplier", "Model A", 4, "4.4.2", 125, .81, -.04])
        product["C5"].number_format = "0000"
        product["F5"].number_format = "0%"
        row, = epbd_records(book, Path("fixture.xlsx"))
        self.assertEqual(row["product_id"], "0004")
        self.assertIn("Débit: 125 m³/h", row["evidence"]["fr"])
        self.assertIn("Rendement: 81 %", row["evidence"]["fr"])
        self.assertIn("L0,2Pa: -0.04 m", row["evidence"]["fr"])
        self.assertIn("Balansventilatie", row["evidence"]["nl"])
        self.assertNotIn("4.4.2", row["evidence"]["nl"])

    def test_pdf_table_keeps_wrapped_title_and_spare_item_role(self):
        def span(text, x, y, size=8, bold=False):
            return {"bbox": (x, y, x + 35, y + 10), "text": text, "size": size,
                    "font": "Test-Bold" if bold else "Test"}

        title = [span("Hexagon Sockets for", 40, 20, 18, True),
                 span("hexagonal screws", 40, 40, 18, True)]
        table = [span("Part No.", 42, 140), span("4003773-", 85, 140), span("mm", 125, 140),
                 span("98 47 17", 42, 155, bold=True), span("020967", 85, 155), span("55", 125, 155),
                 span("12 29 180", 42, 174, bold=True), span("022152", 85, 174),
                 span("Spare part for 98 47 17", 125, 174)]
        blocks = [{"lines": [{"spans": items}]} for items in (title, table)]
        page = SimpleNamespace(number=0, rect=SimpleNamespace(height=800),
                               get_text=lambda *_args, **_options: {"blocks": blocks})
        standard, spare = knipex_rows(page, Path("fixture.pdf"))
        self.assertEqual(standard["product_id"], "98 47 17")
        self.assertEqual(standard["gtin"], "4003773020967")
        self.assertTrue(standard["evidence"]["en"].startswith("Hexagon Sockets for hexagonal screws"))
        self.assertTrue(spare["evidence"]["en"].startswith("Spare part for 98 47 17"))

    def test_epbd_feature_fields_require_unambiguous_source_measurements(self):
        board = {"group_id": "epbd:example", "source": "sample.xlsx!1-1-1"}
        evidence = "Polystyrène expansé | Gamme d'épaisseur min: 0,032 m | Gamme d'épaisseur max: 0.032 m"
        fields = feature_text(board, "fr", evidence)
        self.assertIn("Matériau: EPS", fields)
        self.assertIn("Épaisseur: 32.000 mm", fields)
        ranged = feature_text(board, "fr", evidence.replace("0.032", "0.050"))
        self.assertNotIn("Épaisseur:", ranged)
        self.assertNotIn("Gamme d'épaisseur", ranged)
        self.assertEqual(feature_text({**board, "group_id": "generic"}, "fr", evidence), evidence)
        fan = {"group_id": "epbd:example", "source": "sample.xlsx!4-4"}
        motor = "Ventilation | Type moteur 1: DC | Type moteur 2: AC"
        self.assertEqual(feature_text(fan, "fr", motor), motor)
        self.assertIn("Type de moteur: CC", feature_text(fan, "fr", motor.replace("AC", "DC")))

    def test_wurth_pdf_preserves_printed_ids_and_row_dimensions(self):
        def cell(text, x, y, size=6):
            return {"bbox": (x, y, x + 25, y + 8), "text": text, "size": size,
                    "font": "Test-Bold" if size == 19 else "Test"}

        cells = [cell("METRIC HEX BOLTS", 40, 80, 19), cell("Dia-Thread Pitch (d)", 41, 120),
                 cell("Length (l) mm", 100, 120), cell("Steel 8.8,", 160, 116.5),
                 cell("Clear Zinc", 160, 123.5), cell("P. Qty.", 215, 120),
                 cell("A2 Stainless", 260, 120), cell("M3-0.5", 41, 140),
                 cell("20", 100, 140), cell("057.3..20*", 160, 139.7),
                 cell("25", 215, 140), cell("096.3..20", 260, 139.7),
                 cell("097.3..20", 310, 139.7), cell("057.3..25", 160, 148.2)]
        blocks = [{"lines": [{"spans": cells}]}]
        page = SimpleNamespace(number=0, rect=SimpleNamespace(width=595, height=840),
                               get_text=lambda *_args, **_options: {"blocks": blocks})
        steel, stainless = wurth_metric_bolt_rows(page, Path("fixture.pdf"))
        self.assertEqual(steel["product_id"], "057.3..20")
        self.assertIn("Property class: 8.8 | Surface protection: Clear zinc", steel["evidence"]["en"])
        self.assertEqual(stainless["product_id"], "096.3..20")
        self.assertTrue(stainless["evidence"]["en"].endswith("A2 stainless steel | Length: 20 mm"))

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
