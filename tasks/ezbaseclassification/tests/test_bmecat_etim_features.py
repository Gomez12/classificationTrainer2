"""Verify source-version, membership, measurement and duplicate handling."""

from pathlib import Path
import tempfile
import unittest
from xml.etree.ElementTree import fromstring
from zipfile import ZipFile

from tasks.ezbaseclassification.deliverables.agenttrained.runtime.bmecat_etim_features import (
    EtimFeatureCatalog,
    etim_attributes,
)


IXF = """
<IXF>
<Header><Publication><Number>10</Number></Publication></Header>
<Units><Unit><Code>EU1</Code><Translations><Translation language="EN">
<Abbreviation>mm</Abbreviation></Translation></Translations></Unit></Units>
<Features>
 <Feature><Code>EF1</Code><Type>Alphanumeric</Type><Translations>
  <Translation language="EN"><Description>Material</Description></Translation></Translations></Feature>
 <Feature><Code>EF2</Code><Type>Numeric</Type><Translations>
  <Translation language="EN"><Description>Width</Description></Translation></Translations></Feature>
</Features>
<Values>
 <Value><Code>EV1</Code><Translations><Translation language="EN">
 <Description>Steel</Description></Translation></Translations></Value>
 <Value><Code>EV2</Code><Translations><Translation language="EN">
 <Description>Wood</Description></Translation></Translations></Value>
</Values>
<Classes><Class><Code>EC1</Code><Features>
 <Feature><FeatureCode>EF1</FeatureCode><Values><Value><ValueCode>EV1</ValueCode></Value></Values></Feature>
 <Feature><FeatureCode>EF2</FeatureCode><UnitCode>EU1</UnitCode></Feature>
</Features></Class></Classes></IXF>
"""


def article(*fields, release="ETIM-10.0", class_code="EC1"):
    return fromstring(
        "<PRODUCT><PRODUCT_FEATURES>"
        f"<REFERENCE_FEATURE_SYSTEM_NAME>{release}</REFERENCE_FEATURE_SYSTEM_NAME>"
        f"<REFERENCE_FEATURE_GROUP_ID>{class_code}</REFERENCE_FEATURE_GROUP_ID>"
        f"{''.join(fields)}"
        "</PRODUCT_FEATURES></PRODUCT>"
    )


class BmecatEtimFeaturesTest(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.path = Path(workspace.name) / "fixture.zip"
        with ZipFile(self.path, "w") as archive:
            archive.writestr("fixture.xml", IXF)
        self.catalogs = {10: EtimFeatureCatalog(self.path, 10)}

    def test_preserves_catalog_membership_locale_and_units(self):
        source = article(
            "<FEATURE><FNAME>EF1</FNAME><FVALUE>EV1</FVALUE></FEATURE>",
            "<FEATURE><FNAME>EF2</FNAME><FVALUE>62,5</FVALUE><FUNIT>mm</FUNIT></FEATURE>",
        )
        values = etim_attributes(source, self.catalogs)
        self.assertEqual([(item.label, item.value, item.unit, item.locale) for item in values],
                         [("Material", "Steel", "", "en"), ("Width", "62.5", "mm", "en")])

    def test_ignores_unsupported_versions_classes_values_and_units(self):
        material = "<FEATURE><FNAME>EF1</FNAME><FVALUE>EV1</FVALUE></FEATURE>"
        sources = (
            article(material, release="ETIM-9.0"),
            article(material, release="ECLASS-10.0"),
            article(material, class_code="NC1"),
            article("<FEATURE><FNAME>EF1</FNAME><FVALUE>EV2</FVALUE></FEATURE>"),
            article("<FEATURE><FNAME>EF2</FNAME><FVALUE>100</FVALUE><FUNIT>m</FUNIT></FEATURE>"),
        )
        for source in sources:
            with self.subTest(source=source):
                self.assertEqual(etim_attributes(source, self.catalogs), ())
        with self.assertRaises(ValueError):
            EtimFeatureCatalog(self.path, 9)

    def test_omits_conflicting_duplicate_facts(self):
        source = article(
            "<FEATURE><FNAME>EF2</FNAME><FVALUE>10</FVALUE></FEATURE>",
            "<FEATURE><FNAME>EF2</FNAME><FVALUE>20</FVALUE></FEATURE>",
        )
        self.assertEqual(etim_attributes(source, self.catalogs), ())
