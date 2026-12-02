"""Read the bilingual EPBD workbook and its own product category descriptions."""

from decimal import Decimal
from hashlib import sha256
import re


LOOKUPS = {"fr": "Classification (FR)", "nl": "Classificatie (NL)"}
PRODUCT_HEADERS = {
    "fr": ("Marque", "Nom du produit", "ID_produit", "Classification produit"),
    "nl": ("Merk", "Productnaam", "Product_ID", "Product classificatie"),
}
TECH_END = {"fr": "Début de reconnaissance", "nl": "Begin erkenningstermijn"}
THERMAL_NAMES = {
    "fr": {"lU,i": "Conductivité thermique intérieure", "lU,e": "Conductivité thermique extérieure",
           "RU,i": "Résistance thermique intérieure", "RU,e": "Résistance thermique extérieure"},
    "nl": {"lU,i": "Warmtegeleidingscoëfficiënt binnen", "lU,e": "Warmtegeleidingscoëfficiënt buiten",
           "RU,i": "Warmteweerstand binnen", "RU,e": "Warmteweerstand buiten"},
}
MISSING = frozenset(("", "-", "–", "—", "n/a", "not available", "niet beschikbaar", "non disponible"))
INSULATION_MATERIALS = {
    "fr": {"Polystyrène expansé": "EPS", "Polystyrène extrudé": "XPS", "Verre cellulaire": "Verre cellulaire",
           "Fibres de bois": "Fibre de bois", "Laine de bois": "Laine de bois"},
    "nl": {"Geëxpandeerd polystyreen": "EPS", "Geëxtrudeerd polystyreen": "XPS", "Cellulair glas": "Schuimglas",
           "Houtvezel": "Houtvezel", "Houtwol": "Houtwol"},
}
INSULATION_FEATURES = {
    "fr": ("Isolation thermique: oui", "Matériau", "Épaisseur", "Gamme d'épaisseur"),
    "nl": ("Thermische isolatie: ja", "Materiaal", "Dikte", "Dikterange"),
}
MOTOR_FEATURES = {
    "fr": ("Type moteur", "Type de moteur", {"AC": "CA", "DC": "CC", "CA": "CA", "CC": "CC"}),
    "nl": ("Motortype", "Type motor", {"AC": "AC", "DC": "DC", "CA": "AC", "CC": "DC"}),
}
METRE_VALUE = re.compile(r"(\d+(?:[.,]\d+)?) m")


def clean(value):
    if value is None:
        return ""
    return " ".join(str(value).replace("_x000D_", " ").split())


def is_epbd(book):
    return (set(LOOKUPS.values()) <= set(book.sheetnames)
            and any(re.fullmatch(r"\d+(?:-\d+){1,2}", name) for name in book.sheetnames))


def categories(book):
    result = {}
    for locale, name in LOOKUPS.items():
        stream = book[name].iter_rows(min_row=3, min_col=2, max_col=3, values_only=True)
        result[locale] = {clean(code): clean(caption) for code, caption in stream if code is not None and caption}
    return result


def category_name(identifier, lookup, sheet):
    key = clean(identifier)
    # Parentheses carry a local variant marker after the catalog identifier.
    bare = re.sub(r"\s+\([^)]*\)$", "", key)
    parent = sheet.replace("-", ".")
    inherited = lookup.get(parent) if key.startswith(parent + ".") else ""
    return lookup.get(key) or lookup.get(bare) or inherited or ""


def field_names(headers, short, units, locale):
    names = []
    end = next((i for i, name in enumerate(headers) if name == TECH_END[locale]), len(headers))
    family = ""
    for slot in range(4, end):
        label = clean(headers[slot])
        subfield = clean(short[slot])
        if label:
            family = label
        if subfield in {"min", "max"} and family:
            label = f"{family} {subfield}"
        elif re.fullmatch(r"(?:L0|q1)c?,\d+Pa", subfield):
            # The merged airflow heading also spans the length correction cells.
            label = subfield
        elif not label:
            label = THERMAL_NAMES[locale].get(subfield, subfield)
        symbol = clean(units[slot]).strip("()").strip()
        if label:
            names.append((slot, label, symbol if symbol not in {"-", "[0 … 1]"} else ""))
    return names


def spreadsheet_value(cell, unit):
    value = cell.value
    if type(value) in (int, float) and unit == "%":
        format_code = re.sub(r'"[^"]*"|\\.', "", cell.number_format or "")
        if "%" in format_code:
            return format(value * 100, ".12g")
    return clean(value)


def bad_range_fields(row, abbreviations, units):
    if tuple(abbreviations[4:6]) != ("min", "max") or not units[4] or units[4] != units[5]:
        return set()
    try:
        least, most = (float(clean(row[i].value).replace(",", ".")) for i in (4, 5))
    except ValueError:
        return set()
    return {4, 5} if least > most else set()


def product_evidence(row, descriptions, fields, locale, skip):
    metadata = [descriptions[locale], clean(row[1].value), clean(row[0].value)]
    result = list(dict.fromkeys(filter(None, metadata)))
    for slot, name, unit in fields[locale]:
        if slot in skip:
            continue
        value = spreadsheet_value(row[slot], unit)
        if value.casefold() not in MISSING:
            rendered = f"{value} {unit}" if unit and not value.endswith(unit) else value
            result.append(f"{name}: {rendered}")
    return " | ".join(result)[:1800]


def product_sheet(row):
    group = row.get("group_id")
    if isinstance(group, str) and group.startswith("epbd:"):
        return row["source"].rpartition("!")[2]
    return None


def feature_text(row, locale, evidence):
    """Expose unambiguous measured fields without changing class evidence."""
    sheet = product_sheet(row)
    if not sheet or locale not in LOOKUPS:
        return evidence
    parts = evidence.split(" | ")
    appended = []
    if sheet == "1-1-1":
        thermal, material, thickness, bounds = INSULATION_FEATURES[locale]
        appended.append(thermal)
        if caption := INSULATION_MATERIALS[locale].get(parts[0]):
            appended.append(f"{material}: {caption}")
        bound_names = {f"{bounds} min", f"{bounds} max"}
        values = {}
        facts = [parts[0]]
        for part in parts[1:]:
            name, _, value = part.partition(": ")
            if name not in bound_names:
                facts.append(part)
            elif match := METRE_VALUE.fullmatch(value):
                values[name] = Decimal(match[1].replace(",", "."))
        evidence = " | ".join(facts)
        if len(values) == 2 and len(set(values.values())) == 1:
            millimetres = next(iter(values.values())) * 1000
            appended.append(f"{thickness}: {millimetres:f} mm")
    elif sheet == "4-4":
        source_name, name, translations = MOTOR_FEATURES[locale]
        motors = {part.partition(": ")[2].upper() for part in parts[1:]
                  if re.fullmatch(re.escape(source_name) + r" \d+", part.partition(": ")[0])}
        codes = {translations.get(value) for value in motors}
        if len(codes) == 1 and None not in codes:
            appended.append(f"{name}: {next(iter(codes))}")
    return " | ".join([evidence, *appended])


def epbd_records(book, path):
    lookup = categories(book)
    for sheet in book:
        stream = iter(sheet.iter_rows())
        header = {locale: tuple(clean(cell.value) for cell in next(stream, ())) for locale in LOOKUPS}
        if any(header[locale][:4] != expected for locale, expected in PRODUCT_HEADERS.items()):
            continue
        abbreviations = tuple(clean(cell.value) for cell in next(stream, ()))
        units = tuple(clean(cell.value) for cell in next(stream, ()))
        if not abbreviations or not units:
            continue
        fields = {locale: field_names(names, abbreviations, units, locale) for locale, names in header.items()}
        for ordinal, row in enumerate(stream, 5):
            raw_id = row[2].value
            if raw_id is None or not str(raw_id).strip():
                continue
            identifier_format = row[2].number_format or ""
            if type(raw_id) in (int, float) and float(raw_id).is_integer() and re.fullmatch(r"0{2,}", identifier_format):
                identifier = str(int(raw_id)).zfill(len(identifier_format))
            else:
                identifier = str(raw_id).strip()
            brand, title = (clean(cell.value) for cell in row[:2])
            group = sha256(f"{brand.casefold()}:{(title or identifier).casefold()}".encode()).hexdigest()[:20]
            captions = {locale: category_name(row[3].value, names, sheet.title) for locale, names in lookup.items()}
            skip = bad_range_fields(row, abbreviations, units)
            evidence = {locale: product_evidence(row, captions, fields, locale, skip) for locale in LOOKUPS}
            yield {"product_id": identifier, "supplier_id": brand or None, "manufacturer": brand,
                   "source": f"{path.name}!{sheet.title}", "ordinal": ordinal, "group_id": "epbd:" + group,
                   "gtin": "", "evidence": evidence, "annotations": []}
