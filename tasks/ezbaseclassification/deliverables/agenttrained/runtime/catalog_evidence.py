"""Check exactly supplied catalog captions and typed assortment fields."""

from collections import defaultdict
from dataclasses import dataclass
from unicodedata import normalize


FIELDS = {
    "nl-NL": ("Assortiment", "Bestelde uitvoering", "Leveranciersspecificatie"),
    "en": ("Assortment", "Ordered variant", "Supplier specification"),
    "fr": ("Assortiment", "Version commandée", "Fiche fournisseur"),
    "de": ("Sortiment", "Bestellte Ausführung", "Lieferantenspezifikation"),
}


def literal(value):
    return " ".join(normalize("NFKC", value).casefold().split())


@dataclass(frozen=True)
class CatalogEvidence:
    paths: tuple[str, ...]
    reason: str

    @property
    def corroborated(self):
        return self.paths[0] if self.reason == "corroborated assortment" else None


class CaptionAgreement:
    """Track evidence strength before exposing a catalog match to the classifier."""

    def __init__(self, catalog, title_fields, description_fields):
        self.names = {literal(field) for field in title_fields}
        self.descriptions = {literal(field) for field in description_fields}
        self.assortment_fields = {literal(fields[0]) for fields in FIELDS.values()}
        self.order_fields = {literal(fields[1]) for fields in FIELDS.values()}
        self.signature_fields = {literal(f"{fields[2]} ({locale})"): locale
                                 for fields in FIELDS.values() for locale in catalog.languages}
        self.items = defaultdict(set)
        self.parents = defaultdict(set)
        self.signatures = defaultdict(set)
        self.parent_titles = defaultdict(set)
        for leaf in catalog.leaves:
            parent = leaf.rsplit("/", 1)[0]
            for locale in catalog.languages:
                branch, section, family, item = catalog.labels(leaf, locale)
                if not all((branch, section, family, item)):
                    continue
                path = literal(" / ".join((branch, section, family)))
                self.parents[path].add(parent)
                self.items[literal(item)].add(leaf)
                self.parent_titles[parent].add(literal(family))
                self.signatures[locale, literal(f"{path} / {item}")].add(leaf)

    def inspect(self, evidence):
        names, submitted, assortments, signatures = set(), set(), set(), set()
        for field in evidence.split(" | "):
            key, sep, raw = field.partition(": ")
            if not sep or not raw:
                continue
            key = literal(key)
            if key in self.names:
                names.add(literal(raw))
                continue
            if key in self.descriptions:
                nested_key, sep, raw = raw.partition(": ")
                if not sep or not raw:
                    continue
                key = literal(nested_key)
            value = literal(raw)
            if key in self.order_fields:
                submitted.add(value)
            elif key in self.assortment_fields:
                assortments.add(value)
            elif key in self.signature_fields:
                signatures.add((self.signature_fields[key], value))
        if len(submitted) > 1 or len(names) > 1 or len(assortments) > 1:
            return CatalogEvidence((), "conflicting fields")
        item = next(iter(submitted or names), None)
        if item is None:
            return CatalogEvidence((), "no item caption")
        leaves = self.items.get(item, set())
        if not leaves:
            return CatalogEvidence((), "caption absent")
        if is_typed := bool(assortments):
            parents = self.parents.get(next(iter(assortments)), ())
            leaves = {leaf for leaf in leaves if leaf.rsplit("/", 1)[0] in parents}
            if not leaves:
                return CatalogEvidence((), "item and assortment disagree")
        if signatures and not is_typed:
            return CatalogEvidence((), "translation without assortment")
        for signature in signatures:
            leaves = leaves & self.signatures.get(signature, set())
            if not leaves:
                return CatalogEvidence((), "translations disagree")
        if submitted and names:
            name = next(iter(names))
            exact_name = self.items.get(name, ())
            leaves = {leaf for leaf in leaves if leaf in exact_name
                      or name in self.parent_titles[leaf.rsplit("/", 1)[0]] or name == item}
            if not leaves:
                return CatalogEvidence((), "title and ordered variant disagree")
        if len(leaves) > 1:
            return CatalogEvidence(tuple(sorted(leaves)), "ambiguous caption")
        return CatalogEvidence(tuple(leaves), "corroborated assortment" if is_typed else "literal caption only")
