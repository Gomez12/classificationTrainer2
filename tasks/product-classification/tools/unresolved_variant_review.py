"""Identify conflicting article variants when no delivery selection is recorded."""

from article_field_retrieval import series_scope
from explicit_review import pattern
from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS


VARIANTS_CONFLICT = pattern((
    r"\b(?:two |several )?(?:different|distinct|conflicting) (?:variants|configurations|versions)\b",
    r"\b(?:twee |meerdere )?(?:verschillende|tegenstrijdige|afwijkende) (?:uitvoeringen|varianten|versies)\b",
    r"\b(?:deux |plusieurs )?(?:variantes|versions|configurations) (?:différentes|distinctes|contradictoires)\b",
    r"\b(?:zwei |mehrere )?(?:verschiedene|unterschiedliche|widersprüchliche) "
    r"(?:ausführungen|varianten|versionen)\b",
))
CHOICE_MISSING = pattern((
    r"\b(?:final selection|supplied variant|delivered configuration|selected version)"
    r" (?:is |remains )?(?:missing|unrecorded|unknown|unconfirmed|not specified|not recorded)\b",
    r"\b(?:de keuze|de gekozen uitvoering|de geleverde variant)\b"
    r".{0,22}\b(?:ontbreekt|is onbekend|niet bevestigd|niet vastgelegd)\b",
    r"\b(?:choix final|variante retenue|version livrée)\b"
    r".{0,22}\b(?:non renseigné[e]?|non confirmé[e]?|non indiqué[e]?|inconnu[e]?)\b",
    r"\b(?:auswahl|gewählte variante|gelieferte ausführung)\b"
    r".{0,22}\b(?:fehlt|unbekannt|nicht vermerkt|nicht bestätigt|nicht erfasst)\b",
))


class UnresolvedVariantReview:
    """Preserve review when the article exists but its selected form is unresolved."""

    def choose(self, product):
        if product.reason or not series_scope(product.evidence)["series_and_variant_evidence"]:
            return None
        for piece in product.evidence.split(" | "):
            name, separator, value = piece.partition(": ")
            if (separator and name.strip().casefold() in TITLE_FIELDS | DESCRIPTION_FIELDS
                    and VARIANTS_CONFLICT.search(value) and CHOICE_MISSING.search(value)):
                return "ambiguous_product"
        return None
