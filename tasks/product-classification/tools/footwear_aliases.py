"""Interpret supplier footwear synonyms when an explicit safety grade is present."""

from dataclasses import replace
import re

from footwear_search import GRADE, footwear_candidate


GRADE_FIELDS = {"veiligheidsklasse", "beschermingsklasse", "safety class", "schutzklasse", "classe de sécurité"}
DESCRIPTIVE_FIELDS = {"name", "naam", "articlename", "description", "omschrijving", "beschreibung"}
ALIASES = (
    (re.compile(r"\bwerkschoen\w*\s+met\s+beschermneus\s+(hoog|laag)\b", re.I), r"veiligheidsschoen \1"),
    (re.compile(r"\bbeschermlaars\b", re.I), "veiligheidslaars"),
)
SHAFT_HEIGHT = re.compile(r"\b(hoge|lage) schacht\b", re.I)
SAFETY_SHOE = re.compile(r"\bwerkschoen\w*\s+met\s+beschermneus\b", re.I)


def aliased_footwear_candidate(catalog, product):
    chunks = product.evidence.split(" | ")
    grades = {
        value.strip().upper()
        for chunk in chunks
        for field, _, value in (chunk.partition(": "),)
        if field.casefold() in GRADE_FIELDS and GRADE.fullmatch(value.strip())
    }
    if len(grades) != 1:
        return None
    rewritten = []
    descriptive = []
    for chunk in chunks:
        field, separator, value = chunk.partition(": ")
        if field.casefold() in DESCRIPTIVE_FIELDS:
            descriptive.append(value)
            for expression, replacement in ALIASES:
                value = expression.sub(replacement, value)
        rewritten.append(f"{field}{separator}{value}")
    evidence = " ".join(descriptive)
    heights = {matched.casefold() for matched in SHAFT_HEIGHT.findall(evidence)}
    if len(heights) > 1:
        return None
    if heights and SAFETY_SHOE.search(evidence):
        adjective = heights.pop()
        rewritten.append(f"Description: {adjective} veiligheidsschoen")
    return footwear_candidate(catalog, replace(product, evidence=" | ".join(rewritten)), generic_only=True)
