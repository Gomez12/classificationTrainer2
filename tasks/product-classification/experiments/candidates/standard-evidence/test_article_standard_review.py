"""Check article-level standard review against independent field contrasts."""

from dataclasses import dataclass
from unittest import TestCase

try:
    from runtime.article_standard_review import ArticleStandardReview
except ModuleNotFoundError:
    from article_standard_review import ArticleStandardReview


@dataclass
class Article:
    evidence: str
    source: str = "demo.zip!shop.xml"
    reason: str | None = None


class ArticleStandardReviewTest(TestCase):
    def test_disagreeing_combined_standard_claims_need_review(self):
        guard = ArticleStandardReview()
        contrasts = (
            "Description: Hexagonal nut DIN ISO 4032 | DIN/ISO: 4035",
            "Omschrijving: Sluitring DIN ISO 7089 | DIN / ISO: 7093",
            "Beschreibung: Schraube DIN ISO 4017 | DIN/ISO: 4014",
        )
        for evidence in contrasts:
            with self.subTest(evidence=evidence):
                self.assertEqual(guard.choose(Article(evidence)), "ambiguous_product")

    def test_matching_and_underqualified_claims_keep_the_model_decision(self):
        guard = ArticleStandardReview()
        controls = (
            "Description: Hexagonal nut DIN ISO 4032 | DIN/ISO: 4032",
            "Description: Hexagonal nut DIN 934 | DIN/ISO: 4032",
            "Description: Hexagonal nut ISO 4032 | DIN/ISO: 4035",
            "Description: Hexagonal nut DIN ISO 4032 | DIN: 934",
            "Description: Hexagonal nut DIN ISO 4032 | ISO: 4035",
            "Description: Hexagonal nut DIN ISO 4032-1 | DIN/ISO: 4035",
            "Description: Hexagonal nut DIN ISO 4032 | DIN/ISO: 4035 / 4032",
            "Description: Hexagonal nut DIN ISO 4032 and ISO 4035 | DIN/ISO: 4032",
            "Description: Hexagonal nut DIN ISO 4032 or 4035 | DIN/ISO: 4035",
            "Description: Hexagonal nut without DIN ISO 4032 certification | DIN/ISO: 4035",
            "Description: Hexagonal nut DIN ISO 4032 | Specification 1: DIN/ISO 4035",
            "Description: Hexagonal nut | Specification 1: DIN ISO 4032 | DIN/ISO: 4035",
        )
        for evidence in controls:
            with self.subTest(evidence=evidence):
                self.assertIsNone(guard.choose(Article(evidence)))

    def test_source_and_ingestion_state_are_respected(self):
        evidence = "Description: Hexagonal nut DIN ISO 4032 | DIN/ISO: 4035"
        guard = ArticleStandardReview()
        self.assertIsNone(guard.choose(Article(evidence, "input.tsv")))
        self.assertIsNone(guard.choose(Article(evidence, reason="missing_product_id")))
