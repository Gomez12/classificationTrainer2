"""Describe evidence for the host of a catalogued accessory or spare part."""

from hill_confidence_compatibility_audit import INLINE_HOST_FIELD, evidence_roles
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_inline import split_fields


ACCESSORY_WORDS = frozenset({
    "accessoire", "accessoires", "accessories", "accessory", "ersatzteil", "ersatzteile",
    "onderdeel", "onderdelen", "reserveonderdeel", "reserveonderdelen", "toebehoren", "zubehör",
})
CONNECTORS = frozenset({
    "a", "and", "auf", "avec", "de", "des", "du", "en", "et", "for", "für", "of", "or",
    "pour", "und", "van", "voor", "zu", "zur",
})
FAMILY_MODIFIERS = ACCESSORY_WORDS | CONNECTORS
FEATURES = (
    "accessory_host_missing_for_short_caption",
    "accessory_host_supported_in_product",
    "accessory_host_supported_in_compatibility",
    "accessory_has_only_an_unverified_compatibility_field",
)


class AccessoryEvidence:
    """Use the catalog's localized family labels to identify explicit host evidence."""

    def __init__(self, catalog, terms):
        self.terms = terms
        self.hosts = {}
        self.short_captions = {}
        for leaf in catalog.leaves:
            family = leaf.rpartition("/")[0]
            if family not in self.hosts:
                labels = [tuple(terms(label)) for label in catalog.nodes[family].values()]
                is_accessory = any(ACCESSORY_WORDS.intersection(words) for words in labels)
                self.hosts[family] = {
                    tuple(word for word in words if word not in FAMILY_MODIFIERS)
                    for words in labels if is_accessory
                } - {()}
            if self.hosts[family]:
                captions = [tuple(terms(label)) for label in catalog.nodes[leaf].values()]
                self.short_captions[leaf] = {caption for caption in captions if 0 < len(caption) <= 2}

    def has_phrase(self, phrases, fields):
        normalized = [f" {' '.join(self.terms(field))} " for field in fields]
        return any(f" {' '.join(phrase)} " in value for phrase in phrases for value in normalized)

    def measure(self, original, recovered, leaf):
        host_labels = self.hosts[leaf.rpartition("/")[0]]
        if not host_labels:
            return (0.0,) * len(FEATURES)
        product, host = evidence_roles(recovered)
        if " | " not in original:
            _, inline = split_fields(original, INLINE_HOST_FIELD)
            host.extend(value for values in inline.values() for value in values)
        short = self.has_phrase(self.short_captions[leaf] - host_labels, product)
        in_product = self.has_phrase(host_labels, product)
        in_host = self.has_phrase(host_labels, host)
        unresolved = short and not (in_product or in_host)
        return float(unresolved), float(in_product), float(in_host), float(unresolved and bool(host))
