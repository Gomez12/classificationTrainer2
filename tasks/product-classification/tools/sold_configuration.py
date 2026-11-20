"""Resolve a material variant only after checking the configuration actually supplied."""

from collections import defaultdict
import re

from declared_variant import DeclaredVariant
from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
from role_retrieval import words


PACK_FIELDS = {"set", "kit", "kit included", "as a set", "en set", "satz"}
AFFIRMATIVE = {"ja", "yes", "oui", "true", "wahr"}
NEGATIVE = {"nee", "no", "non", "nein", "false", "falsch"}
PACKED = re.compile(
    r"\b(?:set|kit|jeu|satz)\s+(?:(?:of|van|de|aus)\s+)?(?:[2-9][0-9]*|two|three|twee|deux|zwei)"
    r"(?=\s|stuks|pcs|pièces|stück|in\b|\b)", re.I,
)
TOOLS_INCLUDED = re.compile(
    r"\b(?:incl\.?\s+(?:gereedschap|tools?|outils?|werkzeug)|met gereedschap|with tools|"
    r"avec outils|mit werkzeug|gereedschapsassortiment|werkzeugsortiment|tool assortment)\b\w*", re.I,
)
EQUIPPED = re.compile(
    r"\b(?:met uitrusting|equipped|avec équipement|mit ausstattung|incl\.?\s+(?:gereedschap|tools?|"
    r"outils?|werkzeug)|met gereedschap|with tools|avec outils|mit werkzeug)\b", re.I,
)
UNSUPPLIED = re.compile(
    r"\b(?:zonder|without|sans|ohne|option\w*|compatible\w*)\s+(?:verder\s+)?"
    r"(?:gereedschap\w*|tools?|outils?|werkzeug\w*|set|kit|jeu|satz)\b", re.I,
)
CART = re.compile(r"^(?:gereedschapswagen|tool (?:cart|trolley)|servante d.atelier|werkstattwagen)\b", re.I)
CABINET = re.compile(r"^(?:gereedschapskast|tool cabinet|armoire à outils|werkzeugschrank)\b", re.I)


def fields(evidence):
    titles, descriptions, support, pack_status = [], [], [], set()
    for raw in evidence.split(" | "):
        key, separator, value = raw.partition(": ")
        if not separator:
            continue
        key, value = key.casefold(), value.strip()
        if key in TITLE_FIELDS:
            titles.append(value)
        elif key in DESCRIPTION_FIELDS:
            descriptions.append(value)
        elif key in PACK_FIELDS:
            pack_status.add(value.casefold())
        elif key.startswith(("specification", "specificatie", "uitrusting", "kast uitrusting",
                             "delivery contents", "lieferumfang", "contenu livré")):
            support.append(value)
    return titles, descriptions, support, pack_status


def set_variant(label, role):
    signature = tuple(words(label))
    if not signature or not role:
        return False
    if any(signature == role + (suffix,) or signature == role[:-1] + (role[-1] + suffix,)
           for suffix in ("set", "satz", "kit")):
        return True
    return signature[:2] in {("jeu", "de"), ("set", "de"), ("kit", "de")} and signature[2:] == role


class SoldConfiguration(DeclaredVariant):
    def __init__(self, catalog):
        super().__init__(catalog)
        self.families = defaultdict(list)
        for leaf in sorted(catalog.leaves):
            labels = tuple(catalog.nodes[leaf].values())
            self.families[leaf.rsplit("/", 1)[0]].append((leaf, labels))

    def choose(self, product):
        material_leaf = super().choose(product)
        if not material_leaf:
            return None
        titles, descriptions, support, pack_status = fields(product.evidence)
        family = material_leaf.rsplit("/", 1)[0]
        article = " ".join(descriptions)
        secondary = " ".join(support)
        if any(CART.search(title) for title in titles) and any(CABINET.search(value) for value in support):
            return None

        declared_pack = bool(pack_status & AFFIRMATIVE)
        article_pack = bool(PACKED.search(article))
        if declared_pack or article_pack:
            if pack_status & NEGATIVE or UNSUPPLIED.search(article):
                return None
            if not ((declared_pack and article_pack) or (article_pack and PACKED.search(secondary))):
                return None
            role = tuple(words(titles[0]))
            candidates = {leaf for leaf, labels in self.families[family]
                          if any(set_variant(label, role) for label in labels)}
            return next(iter(candidates)) if len(candidates) == 1 else None

        if EQUIPPED.search(article) and TOOLS_INCLUDED.search(secondary):
            if UNSUPPLIED.search(article + " " + secondary):
                return None
            candidates = {leaf for leaf, labels in self.families[family]
                          if any(TOOLS_INCLUDED.search(label) and not UNSUPPLIED.search(label)
                                 for label in labels)}
            return next(iter(candidates)) if len(candidates) == 1 else None
        return material_leaf
