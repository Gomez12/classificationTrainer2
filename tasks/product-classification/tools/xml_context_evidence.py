"""Identify article descriptions distinct from numbered XML group context."""

import re

from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS


NUMBERED_SPECIFICATION = re.compile(r"specification [0-9]+\Z")
WORDS = re.compile(r"[^\W\d_]+")
METADATA = {"brand", "kind", "type", "suppliername"}


def words(text):
    return {word for word in WORDS.findall(text.casefold()) if len(word) > 2}


def evidence_structure(evidence):
    group, article = set(), set()
    numbered, properties = 0, 0
    for piece in evidence.split(" | "):
        name, separator, body = piece.partition(": ")
        if not separator or not body:
            continue
        name = name.casefold().strip()
        if NUMBERED_SPECIFICATION.fullmatch(name):
            numbered += 1
        elif name in TITLE_FIELDS:
            group.update(words(body))
        elif name in DESCRIPTION_FIELDS:
            article.update(words(body))
        elif name not in METADATA:
            properties += 1
    distinct = len(article) >= 4 and len(article - group) >= 2
    return numbered, bool(article), distinct, properties


def has_distinct_xml_article(product):
    source = product.source.rsplit("!", 1)[-1].casefold()
    numbered, _, distinct, _ = evidence_structure(product.evidence)
    return bool(not product.reason and source.endswith(".xml") and numbered and distinct)
