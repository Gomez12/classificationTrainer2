"""Check whether a proposed value is grounded in a field-specific evidence span."""

from functools import lru_cache
import re

from .decisions import compact, numeric_options
from .feature_evidence import FEATURE_ALIASES, GERMAN_VALUES, product_evidence

LOCAL_FIELD_TERMS = {
    "EF004101": ("Erfassungswinkel", "Erkennungswinkel", "scan angle", "detectiehoek", "angle de détection"),
    "EF001323": ("seitliche Reichweite", "maximale Reichweite seitlich", "lateral reach"),
    "EF001322": ("frontale Reichweite", "maximale Reichweite frontal", "frontal reach"),
    "EF007789": ("Wandstärke", "Wanddicke", "wall thickness", "wanddikte", "épaisseur de paroi"),
    "EF009347": ("maximale Systemleistung", "Systemleistung", "rated system power"),
    "EF008732": ("Erkennungsweite", "Erkennungsentfernung", "recognition distance"),
    "EF001992": ("digitale Eingänge", "Digitaleingänge", "digital inputs"),
    "EF000035": ("Lampenleistung", "lamp power", "lampvermogen", "puissance de la lampe"),
    "EF003561": ("Höheneinheiten", "rack units", "rackeenheden", "unités de hauteur"),
}
FINISH_CAPTIONS = {
    "Matt": ("matt", "mat", "mate"),
    "Glossy": ("glänzend", "hoogglans", "brillant", "gloss", "glossy"),
}
MATERIAL_QUALITY = {"Brass", "Copper", "Aluminium", "Steel", "Stainless steel"}
PART_DESCRIPTION = re.compile(r"\b(?:dichtung|seal|joint|afdichting|adapter|option|compatible)\b", re.I)
MEASUREMENT_LINK = re.compile(r"^(?:(?:ca\.|circa|von|bis zu|about|of|jusqu['’]à|ongeveer|approximately)\s+)*",
                              re.I)


def fixed_value(value):
    return tuple(value) if isinstance(value, list) else value


def number_mentions(catalog, spec, kind, fragment):
    if not re.match(r"[-+]?\d", fragment):
        return []
    return [value for value, caption in numeric_options(catalog, spec["unit"], kind, fragment)
            if fragment.casefold().startswith(caption.casefold())]


@lru_cache(maxsize=4096)
def field_marks(names):
    terms = "|".join(re.escape(name) for name in sorted(names, key=lambda name: (-len(name), name)))
    return re.compile(rf"(?<![\w/-])(?:{terms})(?![\w/-])\s*[:=]?\s*", re.I)


def witnessed_values(catalog, cls, code, segments, candidates):
    """Return proposed values that have an identifiable field and value in the source."""
    spec = cls["features"][code]
    feature = catalog["Feature"][code]
    kind = feature["type"]
    if not segments:
        return set()
    if kind in {"Numeric", "Range"}:
        options = {fixed_value(candidate) for candidate in candidates}
        supported = set()
        names = (set(feature["labels"].values()) | set(FEATURE_ALIASES.get(code, ()))
                 | set(LOCAL_FIELD_TERMS.get(code, ()))) - {""}
        if names:
            marks = field_marks(tuple(sorted(names)))
            measurements = set()
            for segment in segments:
                for mark in marks.finditer(segment):
                    fragment = MEASUREMENT_LINK.sub("", segment[mark.end():][:60], count=1).strip()
                    measurements.update(fixed_value(value) for value in number_mentions(catalog, spec, kind, fragment))
            if len(measurements) == 1:
                supported.update(measurements & options)
        if code == "EF006584":
            clocks = {int(match) for segment in segments[:2] for match in
                      re.findall(r"(?<![\d.,])(1[0-2]|[1-9])\s*h(?![a-z])", segment, re.I)}
            if len(clocks) == 1:
                supported.update(clocks & options)
        return supported
    if kind == "Alphanumeric" and code in {"EF006569", "EF001257"}:
        texts = [f" {compact(PART_DESCRIPTION.split(segment, 1)[0])} " for segment in segments[:2]]
        supported = set()
        for value in candidates:
            entry = catalog["Value"].get(value)
            if not entry or value not in spec["values"]:
                continue
            caption = entry["labels"].get("EN")
            aliases = {compact(name) for name in entry["labels"].values() if name}
            if code == "EF006569":
                aliases.update(FINISH_CAPTIONS.get(caption, ()))
            elif caption in MATERIAL_QUALITY:
                aliases.update(GERMAN_VALUES.get(caption, ()))
            else:
                continue
            if any(alias and any(f" {alias} " in text for text in texts) for alias in aliases):
                supported.add(value)
        return supported
    return set()


def value_supported(catalog, cls, code, locale, evidence, value):
    segments = list(product_evidence(evidence, strict=True))
    return bool(witnessed_values(catalog, cls, code, segments, [value]))
