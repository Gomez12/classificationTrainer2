"""Promote lexically supported candidates with an exact catalog standard match."""

from collections import defaultdict
import re
from unicodedata import normalize

from product_names import named_fields


STANDARD = re.compile(
    r"\b(?P<scheme>din|iso|en|ansi|aisi|astm|nfe|nf[ -]?e|jis|bs)[ -]?"
    r"(?P<code>[a-z]?[ -]?[0-9]{2,6}(?:[-/][0-9]{1,5})?[a-z]?)\b"
    r"|\bskg[ ]?(?P<stars>\*{1,3})(?!\*)",
    re.IGNORECASE,
)
NEGATED = re.compile(r"\b(?:geen|zonder|not|without|kein|ohne|sans|non)\b", re.IGNORECASE)
TOKEN = re.compile(r"[^\W_]{4,}")


def standard_keys(text):
    values = set()
    for match in STANDARD.finditer(text):
        if NEGATED.search(text[max(0, match.start() - 14):match.start()]):
            continue
        if stars := match["stars"]:
            values.add(("skg", str(len(stars))))
            continue
        scheme = re.sub(r"[ -]", "", match["scheme"]).lower()
        sections = match["code"].lower().replace(" ", "").split("/")
        values.update((scheme, section.lstrip("-")) for section in sections)
    return values


def words(text):
    text = normalize("NFKD", text.casefold())
    return {term for term in TOKEN.findall(text) if not term.isdecimal()}


def product_words(evidence):
    names, descriptions = named_fields(evidence)
    return set().union(*(words(value) for value in (names or descriptions)))


def overlaps_role(lexical, catalog_terms):
    return any(a == b or (min(len(a), len(b)) >= 4 and (a.endswith(b) or b.endswith(a)))
               for a in lexical for b in catalog_terms)


class TechnicalRetrieval:
    def __init__(self, catalog, lexical):
        self.lexical = lexical
        self.by_standard = defaultdict(dict)
        for path in catalog.leaves:
            for label in catalog.nodes[path].values():
                keys = standard_keys(label)
                if keys:
                    values = words(STANDARD.sub("", label.partition(",")[0]))
                    for key in keys:
                        self.by_standard[key].setdefault(path, set()).update(values)

    def retrieve(self, evidence, limit, language):
        standards = standard_keys(evidence) & self.by_standard.keys()
        names = product_words(evidence) if standards else set()
        candidates = {path for key in standards for path, types in self.by_standard[key].items()
                      if overlaps_role(names, types)}
        if not candidates:
            return self.lexical.retrieve(evidence, limit, language)
        baseline = self.lexical.retrieve(evidence, max(48, limit * 3), language)
        if not baseline:
            return []
        scores = dict(baseline)
        top = baseline[0][1]
        for path in candidates:
            if path in scores:
                scores[path] += 0.25 * top
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]
