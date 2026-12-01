"""Use corroborated product wording to narrow candidates for manual review."""

from collections import defaultdict
import re

from .catalog_evidence import CaptionAgreement, literal


PENETRATING_OIL_NAMES = {"kruipolie", "super kruipolie"}
PENETRATING_OIL_DESCRIPTION = re.compile(r"(?:super )?kruipolie(?: \d+(?:[,.]\d+)? ?(?:ml|l))?")
OIL_CANDIDATES = ("lossingsmiddel", "smeerolie")
SPRAY_CANDIDATE = "smeerspray"


class ReviewShortlist:
    def __init__(self, catalog, title_fields, description_fields):
        self.agreement = CaptionAgreement(catalog, title_fields, description_fields)
        self.sections = defaultdict(set)
        for path, labels in catalog.nodes.items():
            if path.count("/") == 1:
                for label in labels.values():
                    self.sections[literal(label)].add(path)
        self.lubricants = self.sections["smeermiddelen"]

    def section(self, fields):
        kinds = fields.get("kind", set()) | fields.get("product type", set()) | fields.get("producttype", set())
        if len(kinds) != 1:
            return None
        paths = self.sections.get(next(iter(kinds)), ())
        return next(iter(paths)) if len(paths) == 1 else None

    def penetrating_oil_choices(self, fields, section):
        names = {name for key in self.agreement.names for name in fields.get(key, ())}
        if section not in self.lubricants or not names or not names <= PENETRATING_OIL_NAMES:
            return []
        descriptions = fields.get("description", set()) | fields.get("omschrijving", set())
        if not descriptions or not all(PENETRATING_OIL_DESCRIPTION.fullmatch(value) for value in descriptions):
            return []
        packaging = fields.get("verpakking", set()) | fields.get("packaging", set())
        labels = OIL_CANDIDATES + ((SPRAY_CANDIDATE,) if packaging == {"spuitbus"} else ())
        return [path for label in labels for path in sorted(self.agreement.items.get(label, ()))
                if path.startswith(section + "/")]

    def proposals(self, evidence):
        fields = defaultdict(set)
        for segment in evidence.split(" | "):
            key, separator, value = segment.partition(": ")
            if separator and value.strip():
                fields[literal(key)].add(literal(value))
        section = self.section(fields)
        if options := self.penetrating_oil_choices(fields, section):
            return "penetrating oil with declared lubricant type", options
        captions = self.agreement.inspect(evidence)
        if captions.corroborated:
            return "caption with corroborated assortment", list(captions.paths)
        if section and captions.paths:
            supported = [path for path in captions.paths if path.startswith(section + "/")]
            if supported:
                return "caption with declared product type", supported
        return None, []
