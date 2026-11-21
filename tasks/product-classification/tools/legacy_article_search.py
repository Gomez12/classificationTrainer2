"""Retrieve sold articles from a legacy title and corroborating specifications."""

from functools import lru_cache
import re

from product_names import normalized_name
from role_retrieval import words
from sparse_part_review import FIELD_ROLES, PART_CODE
from structured_tool_drive import BIT_LABELS, working_profiles
from xml_context_search import XMLContextSearch


MODES = {"legacy_article_title", "legacy_article_detail", "legacy_article_normalized", "legacy_article_confirmed"}
SPECIFICATION = {"specification", "specificatie", "spezifikation", "spécification"}
CONTEXT = re.compile(r"\b(?:passend op|passend für|compatible|compatibel|fits|suitable for|for every|"
                     r"voor elke|te gebruiken in combinatie|geschikt voor)\b", re.I)
SENTENCES = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ])")
BIT = re.compile(r"\b(?:schroefbits?|schrauberbits?|screwdriver bits?)\b", re.I)
DIMENSION_JOIN = re.compile(r"(?<=\d)\s*[x×]\s*(?=\d)", re.I)
DRILL_DRIVER = re.compile(r"\bboor\s*[-/]\s*/?\s*schroefmachine\b", re.I)
FLUORESCENT = re.compile(r"\btl[ -]buis\b", re.I)
LED = re.compile(r"\bled\b", re.I)
MAINS = re.compile(r"\b(?:(?:110|115|120|127|220|230|240)\s*v\b|netspanning|mains powered)", re.I)
ACCESSORY = re.compile(r"\b(?:holster|adapter|koffer|houder|oplader|accessoire|toebehoren|holder|case|charger)\b", re.I)
BATTERY = re.compile(r"\b(?:accu(?:s)?|batterij\w*|cordless|rechargeable batter\w*|akku\w*)\b", re.I)


def normalized_legacy_fields(evidence):
    fields = {}
    for segment in evidence.split(" | "):
        key, separator, value = segment.partition(": ")
        tag = normalized_name(key)
        role = "specification" if tag in SPECIFICATION else FIELD_ROLES.get(tag)
        if not separator or role is None or role in fields or not value.strip():
            return None
        fields[role] = value.strip()
    required = {"title", "description", "specification", "brand", "code"}
    if fields.keys() != required or normalized_name(fields["title"]) != normalized_name(fields["description"]):
        return None
    code = fields["code"]
    if not PART_CODE.fullmatch(code) or not any(character.isdecimal() for character in code):
        return None
    return fields


def confirmed_sentences(title, specification):
    title_terms = {token for token in words(title) if token.isalpha() and len(token) >= 3}
    ranked = []
    for ordinal, sentence in enumerate(SENTENCES.split(specification[:1000])):
        if CONTEXT.search(sentence):
            continue
        overlap = title_terms.intersection(words(sentence))
        if overlap:
            ranked.append((-len(overlap), ordinal, sentence[:130]))
    return [sentence for _, _, sentence in sorted(ranked)[:2]]


def exact_alias(title, details):
    if BIT.search(title):
        indicated = working_profiles([DIMENSION_JOIN.sub(" ", title)])
        confirmed = working_profiles([DIMENSION_JOIN.sub(" ", line) for line in details])
        if len(indicated) == 1 and indicated == confirmed:
            label = BIT_LABELS.get(next(iter(indicated)))
            if label:
                return f"bit {label}"
    if match := DRILL_DRIVER.search(title):
        return title[:match.start()] + "boorschroefmachine" + title[match.end():]
    if FLUORESCENT.search(title) and any(FLUORESCENT.search(line) for line in details) and not LED.search(
            " ".join([title, *details])):
        return "fluorescentielamp tl"
    return ""


def confirmed_article_alias(title, specification, details):
    alias = exact_alias(title, details)
    if DRILL_DRIVER.search(title) and (MAINS.search(title) or ACCESSORY.search(title)
                                      or not BATTERY.search(f"{title} {specification}")):
        return ""
    return alias


class LegacyArticleSearch(XMLContextSearch):
    def __init__(self, lexical, mode):
        super().__init__(lexical, "xml_rank_article_fields")
        self.lexical, self.mode = lexical, mode

    @lru_cache(maxsize=512)
    def query(self, product):
        fields = normalized_legacy_fields(product.evidence)
        if not fields:
            return None
        title = fields["title"][:160]
        if self.mode == "legacy_article_title":
            return title
        details = confirmed_sentences(title, fields["specification"])
        alias = ""
        if self.mode == "legacy_article_confirmed":
            alias = confirmed_article_alias(title, fields["specification"], details)
            if not alias:
                return None
        elif self.mode == "legacy_article_normalized":
            alias = exact_alias(title, details)
        return " ".join(part for part in (alias, title, *details) if part)

    def retrieve_product(self, product, limit):
        if query := self.query(product):
            return self.lexical.retrieve(query, limit, product.language)
        return super().retrieve_product(product, limit)
