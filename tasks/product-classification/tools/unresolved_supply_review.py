"""Recognize explicit uncertainty about the supplied item in article fields."""

from article_field_retrieval import series_scope
from explicit_review import pattern
from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS


UNRESOLVED = pattern((
    r"\b(?:delivered|supplied|ordered) (?:article|item|product|part) (?:is|remains) "
    r"(?:unconfirmed|not confirmed|unspecified|unclear)\b",
    r"\border (?:gives no selection|does not specify (?:which|the selected))\b.{0,80}"
    r"\b(?:shown|pictured|displayed|illustrated|article|products?)\b",
    r"\b(?:geleverde|bestelde) (?:artikel|product|onderdeel) (?:is|blijft) "
    r"(?:niet bevestigd|onbekend|onduidelijk)\b",
    r"\b(?:bestelling|bestelregel)\b.{0,50}\bgeen (?:artikel|product|onderdeel) (?:gekozen|aangeduid)\b",
    r"\b(?:article|produit|pièce) (?:livr[ée]e?|command[ée]e?) (?:reste à confirmer|n['’]est pas confirm[ée]e?)\b",
    r"\bcommande ne précise pas\b.{0,75}\b(?:articles? illustrés?|produits? présentés?|lequel|laquelle)\b",
    r"\b(?:gelieferte[sr]?|bestellte[sr]?) (?:artikel|produkt|teil) "
    r"(?:ist|bleibt) (?:nicht bestätigt|ungeklärt|unbekannt)\b",
    r"\b(?:bestellung|bestellzeile)\b.{0,50}\bkeine auswahl\b.{0,55}"
    r"\b(?:abgebildeten|gezeigten) (?:artikel|produkte|teile)\b",
))


class UnresolvedSupplyReview:
    """Preserve delivery uncertainty before filtering separate supplier series evidence."""

    def choose(self, product):
        if product.reason or not series_scope(product.evidence)["series_and_variant_evidence"]:
            return None
        for piece in product.evidence.split(" | "):
            name, separator, value = piece.partition(": ")
            if separator and name.strip().casefold() in TITLE_FIELDS | DESCRIPTION_FIELDS and UNRESOLVED.search(value):
                return "insufficient_information"
        return None
