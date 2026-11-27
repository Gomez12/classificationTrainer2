"""Check exact sold-title evidence in archived supplier descriptions."""

from collections import defaultdict
from re import findall

from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal


def words(value):
    return tuple(findall(r"\w+", literal(value)))


class CorroboratedTitle:
    """Prefer a unique official caption with support from two supplied fields."""

    def __init__(self, agreement):
        self.agreement = agreement
        titles = {words(caption) for caption in agreement.items}
        self.variants = defaultdict(set)
        for title in titles:
            for size in range(1, len(title)):
                stem = title[:size]
                if stem in titles:
                    self.variants[stem].add(title[size:])

    def match(self, evidence):
        titles, descriptions, specifications = set(), set(), set()
        for record in evidence.split(" | "):
            field, separator, value = record.partition(": ")
            if not separator or not value:
                continue
            field = literal(field)
            if field in self.agreement.names:
                titles.add(literal(value))
            elif field in self.agreement.descriptions:
                descriptions.add(words(value))
            elif field == "specificationheader":
                specifications.add(words(value))
        if len(titles) != 1 or len(descriptions) != 1 or len(specifications) != 1:
            return None
        title = next(iter(titles))
        paths = self.agreement.items.get(title, ())
        if len(paths) != 1:
            return None
        prefix = words(title)
        size = len(prefix)
        details, header = next(iter(descriptions)), next(iter(specifications))
        if not prefix or details[:size] != prefix or header[:size] != prefix:
            return None
        if len(details) <= size or len(header) <= size:
            return None
        for suffix in self.variants.get(prefix, ()):
            width = len(suffix)
            if any(content[index:index + width] == suffix
                   for content in (details, header) for index in range(size, len(content) - width + 1)):
                return None
        return next(iter(paths))
