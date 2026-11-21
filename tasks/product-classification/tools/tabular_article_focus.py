"""Compare a noise-reduced article query with the original tabular ranking."""

from functools import lru_cache
import re

from catalog_qualifier_guard import FIELDS
from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
from role_retrieval import words
from technical_retrieval import STANDARD
from xml_context_search import XMLContextSearch


TABULAR_FOCUS_MODES = {"tabular_focused_article", "tabular_focused_reserve"}
TRAITS = set().union(*FIELDS.values()) | {"kopvorm", "montage", "snijvorm", "vorm", "surface",
                                      "materiaal steel", "aandrijving", "afwerkingstype"}
TECHNICAL = re.compile(r"\b(?:ip\d{2}|sds(?:[ -]?(?:plus|max))?|torx|pozidriv|phillips|"
                       r"\d{1,3}(?:[.,]\d+)?[ ]?(?:vac|vdc|v))\b", re.IGNORECASE)
MODEL = re.compile(r"\b[A-Z]{2,}[- ]?[0-9]{2,}[A-Z0-9-]*\b")
MEASURES = re.compile(r"\b\d+(?:[.,]\d+)?(?:\s*[x×/]\s*\d+(?:[.,]\d+)?)*\s*"
                      r"(?:mm|cm|µm|kg|gr|ml|lumen|db|kg/m2)\b", re.IGNORECASE)
LONG_NUMBER = re.compile(r"\b\d{4,}\b")


def is_tabular_article(product):
    return product.location.startswith("row:") and product.source.rsplit("!", 1)[-1].casefold().endswith((".txt", ".tsv"))


def cleaned_text(value, brands):
    technical = [match.group() for regex in (STANDARD, TECHNICAL) for match in regex.finditer(value)]
    body = TECHNICAL.sub(" ", STANDARD.sub(" ", value))
    for brand in brands:
        body = re.sub(r"(?<!\w)" + re.escape(brand) + r"(?!\w)", " ", body, flags=re.IGNORECASE)
    body = LONG_NUMBER.sub(" ", MODEL.sub(" ", MEASURES.sub(" ", body)))
    return " ".join((" ".join(body.split()).strip(" .,:;"), *technical)).strip()


def article_focus(evidence):
    entries = [part.partition(": ") for part in evidence.split(" | ")]
    names = [(label.casefold().strip(), value) for label, sep, value in entries if sep and value]
    brands = {value.strip() for field, value in names if field in {"brand", "merk"} and len(value.strip()) >= 3}
    role = [cleaned_text(value, brands) for key, value in names if key in TITLE_FIELDS | DESCRIPTION_FIELDS]
    if not any(word.isalpha() and len(word) > 2 for item in role for word in words(item)):
        return ""
    traits = [cleaned_text(value, brands) for key, value in names if key in TRAITS and len(value) <= 100]
    role_terms = {word for item in role for word in words(item) if word.isalpha() and len(word) >= 4}
    for key, value in names:
        if key != "specificationheader":
            continue
        first = re.split(r"[.!?](?=\s|$)", value[:240], maxsplit=1)[0]
        if len(role_terms.intersection(words(first))) >= 2:
            traits.append(cleaned_text(first, brands))
            break
    return " | ".join(dict.fromkeys(item for item in role + traits if item))


class TabularArticleFocus(XMLContextSearch):
    def __init__(self, lexical, mode):
        super().__init__(lexical, "xml_rank_article_fields")
        self.lexical = lexical
        self.reserve = mode == "tabular_focused_reserve"

    @lru_cache(maxsize=512)
    def views(self, product):
        baseline = super().retrieve_product(product, 48)
        focused = article_focus(product.evidence) if is_tabular_article(product) else ""
        return baseline, self.lexical.retrieve(focused, 48, product.language) if focused else ()

    def retrieve_product(self, product, limit):
        baseline, focused = self.views(product)
        if not focused:
            return baseline[:limit]
        if not self.reserve:
            return focused[:limit]
        if len(baseline) < 8:
            return baseline[:limit]
        candidate = focused[0][0]
        if candidate in dict(baseline[:8]):
            return baseline[:limit]
        paths = [leaf for leaf, _ in baseline if leaf != candidate]
        paths.insert(7, candidate)
        return [(leaf, score) for leaf, (_, score) in zip(paths, baseline)][:limit]
