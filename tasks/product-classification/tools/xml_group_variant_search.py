"""Use group qualifiers when a WebshopXML article contains only logistics text."""

from collections import defaultdict
import re

from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
from xml_context_evidence import METADATA, NUMBERED_SPECIFICATION, has_distinct_xml_article, words
from xml_context_search import XMLContextSearch


XML_GROUP_VARIANT_MODE = "xml_rank_group_variant"
LOGISTICS = {
    "nl": ("leveringsregel voorraadregel artikelregel", "vak doos pallet nieuw voorraad aantallen verpakking"),
    "en": ("stock shipment delivery", "entry line listing item bay bin box boxed packed new packaging"),
    "fr": ("stock livraison", "référence ligne rayon boîte neuf neuve emballage carton article"),
    "de": ("lagerposition lieferposition bestand", "fach karton verpackt neu lager verpackung bestand"),
}
TOKEN = re.compile(r"[^\W_]+")


def tokens(value):
    return tuple(TOKEN.findall(value.casefold()))


def contains(sequence, phrase):
    return any(sequence[index:index + len(phrase)] == phrase
               for index in range(len(sequence) - len(phrase) + 1))


def administrative_article(description, language):
    profile = LOGISTICS.get(language)
    if not profile:
        return False
    markers, qualifiers = (set(value.split()) for value in profile)
    found = words(description)
    return bool(found & markers and found <= markers | qualifiers)


def fields(evidence):
    names, descriptions, context = [], [], []
    for part in evidence.split(" | "):
        key, separator, value = part.partition(": ")
        if not separator or not value:
            continue
        name = key.strip().casefold()
        if name in TITLE_FIELDS:
            names.append(value)
        elif name in DESCRIPTION_FIELDS:
            descriptions.append(value)
        elif NUMBERED_SPECIFICATION.fullmatch(name):
            context.append(tokens(value))
        elif name not in METADATA:
            return None
    if len(names) != 1 or len(descriptions) != 1 or not context:
        return None
    return tokens(names[0]), descriptions[0], context


class XMLGroupVariantSearch(XMLContextSearch):
    def __init__(self, catalog, lexical):
        super().__init__(lexical, "xml_rank_article_fields")
        self.catalog = catalog
        self.families = defaultdict(list)
        for leaf in catalog.leaves:
            self.families[leaf.rsplit("/", 1)[0]].append(leaf)

    def options(self, paths, language, group_name, snippets):
        result = set()
        for path in paths:
            name = tokens(self.catalog.nodes[path].get(language, ""))
            additional = name[len(group_name):]
            if additional and name[:len(group_name)] == group_name:
                if any(contains(snippet, additional) for snippet in snippets):
                    result.add(path)
        return result

    def retrieve_product(self, product, limit):
        if has_distinct_xml_article(product) and (values := fields(product.evidence)):
            group_name, description, snippets = values
            language = product.language.split("-", 1)[0]
            if group_name and administrative_article(description, language):
                original = self.baseline.retrieve(product.evidence, max(24, limit), product.language)
                locale = next((tag for tag in self.catalog.languages if tag.split("-", 1)[0] == language), None)
                if locale:
                    matches = self.options((path for path, _ in original), locale, group_name, snippets)
                    families = {leaf.rsplit("/", 1)[0] for leaf in matches}
                    if len(matches) == len(families) == 1:
                        family, = families
                        supported = self.options(self.families[family], locale, group_name, snippets)
                        if supported == matches and any(path in supported for path, _ in original[:limit]):
                            return original[:limit]
        return super().retrieve_product(product, limit)
