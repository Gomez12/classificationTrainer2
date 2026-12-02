"""Stream supplier and ETIM reference XML without resolving entities."""

from collections import defaultdict
from hashlib import sha256
from pathlib import PurePosixPath
import re
from zipfile import ZipFile

from defusedxml.ElementTree import iterparse


def tag(node):
    return node.tag.rsplit("}", 1)[-1]


def text(node):
    return " ".join(" ".join(node.itertext()).split())


def walk_records(stream, record_tags, metadata):
    stack = []
    active = 0
    for event, node in iterparse(stream, events=("start", "end")):
        name = tag(node)
        if event == "start":
            if not stack:
                metadata["root"] = name
                metadata["language"] = node.get("language", "")
            stack.append(node)
            if not active and name in record_tags:
                active = len(stack)
            continue
        parent = stack[-2] if len(stack) > 1 else None
        if len(stack) == active:
            yield node
            active = 0
        if not active:
            if name == "SUPPLIER_NAME" and parent is not None and tag(parent) == "SUPPLIER":
                metadata["supplier"] = text(node)
            if name == "LANGUAGE" and parent is not None and tag(parent) == "CATALOG":
                if node.get("default", "").lower() == "true" or not metadata.get("language"):
                    metadata["language"] = text(node)
            if name == "Number" and parent is not None and tag(parent) == "Publication":
                metadata["release"] = text(node)
            if parent is not None:
                parent.remove(node)
        stack.pop()


def child_text(node, name):
    return node.findtext("{*}" + name, "").strip()


def localized(node, field):
    return {translation.get("language", ""): child_text(translation, field)
            for translation in node.findall("{*}Translations/{*}Translation")}


def catalog(path):
    with ZipFile(path) as bundle:
        members = [item for item in bundle.infolist() if item.filename.lower().endswith(".xml")]
        if len(members) != 1 or members[0].file_size > 256 * 1024**2:
            raise ValueError("Expected one bounded IXF document")
        metadata = {}
        tables = defaultdict(dict)
        with bundle.open(members[0]) as stream:
            for node in walk_records(stream, {"Class", "Feature", "Value", "Unit", "Group"}, metadata):
                code = child_text(node, "Code")
                kind = tag(node)
                if not code:
                    continue
                entry = {"labels": localized(node, "Description")}
                if kind == "Unit":
                    entry["symbols"] = localized(node, "Abbreviation")
                if kind == "Feature":
                    entry["type"] = child_text(node, "Type")
                if kind == "Class":
                    entry["group"] = child_text(node, "GroupCode")
                    entry["synonyms"] = [text(n) for n in node.findall(".//{*}Synonym")]
                    entry["features"] = {
                        child_text(feature, "FeatureCode"): {
                            "unit": child_text(feature, "UnitCode") or None,
                            "values": [text(value) for value in feature.findall(".//{*}ValueCode")],
                        } for feature in node.findall("{*}Features/{*}Feature")
                    }
                tables[kind][code] = entry
    return metadata["release"] + ".0", dict(tables)


LANGUAGES = {"deu": "de", "ger": "de", "eng": "en", "dut": "nl", "nld": "nl",
             "fra": "fr", "fre": "fr", "1043": "nl", "1033": "en", "1036": "fr", "9": "en", "12": "fr"}


def language(value):
    value = value.lower().split("-")[0]
    return LANGUAGES.get(value, value)


def product_rows(stream, source, metadata):
    for ordinal, node in enumerate(walk_records(stream, {"PRODUCT", "ARTICLE", "Article", "Item"}, metadata), 1):
        ident = next((value for field in ("SUPPLIER_PID", "SUPPLIER_AID", "ArticleNumber")
                      if (value := child_text(node, field))), node.get("id") or node.get("ID"))
        if not ident:
            yield {"source": source, "ordinal": ordinal, "product_id": None}
            continue
        supplier = metadata.get("supplier", "")
        fields = defaultdict(list)
        captions = defaultdict(list)
        for field in node.iter():
            name = tag(field)
            if name in {"DESCRIPTION_SHORT", "DESCRIPTION_LONG", "KEYWORD", "Description", "Title", "Name"}:
                lang = language(field.get("lang") or field.get("{http://www.w3.org/XML/1998/namespace}lang")
                                or metadata.get("language", ""))
                if value := text(field):
                    captions[lang].append((name, value))
            elif name in {"MANUFACTURER_NAME", "MANUFACTURER_PID", "INTERNATIONAL_PID", "EAN"}:
                if value := text(field):
                    fields[name].append(value)
        translated = {lang: " | ".join(dict.fromkeys(value for _, value in values))[:1800]
                      for lang, values in captions.items()}
        title = next((value for values in captions.values() for name, value in values
                      if name in {"DESCRIPTION_SHORT", "Title", "Name"}), "")
        manufacturer = next(iter(fields["MANUFACTURER_NAME"]), supplier)
        series = re.split(r"\b\d|\b(?=[A-Z]+[-/])", title, maxsplit=1)[0].casefold()
        series = " ".join(re.findall(r"\w+", series)[:3])
        if not series:
            series = " ".join(re.findall(r"\w+", title.casefold())[:2])
        group_key = f"{manufacturer.casefold().strip()}|{series}"
        gtin = next(iter(fields["INTERNATIONAL_PID"] or fields["EAN"]), "")
        annotations = []
        for block in list(node.findall("{*}PRODUCT_FEATURES")) + list(node.findall("{*}ARTICLE_FEATURES")):
            system = child_text(block, "REFERENCE_FEATURE_SYSTEM_NAME")
            group = child_text(block, "REFERENCE_FEATURE_GROUP_ID")
            records = [(child_text(feature, "FNAME"), [text(v) for v in feature.findall("{*}FVALUE")])
                       for feature in block.findall("{*}FEATURE")]
            annotations.append((system, group, records))
        yield {"product_id": ident, "supplier_id": supplier or manufacturer or None,
               "manufacturer": manufacturer, "gtin": gtin, "group_id": sha256(group_key.encode()).hexdigest()[:20],
               "source": source, "ordinal": ordinal, "evidence": translated, "annotations": annotations}


def archive_members(bundle):
    for item in bundle.infolist():
        name = PurePosixPath(item.filename)
        if not item.is_dir() and "__MACOSX" not in name.parts and name.suffix.lower() in {".xml", ".txt"}:
            yield item


def webshop_rows(stream, source, metadata):
    """Read article groups together with their property headers and group evidence."""
    ordinal = 0
    for group in walk_records(stream, {"ArticleGroup", "ProductGroup"}, metadata):
        old = tag(group) == "ProductGroup"
        supplier = group.find("{*}Supplier")
        supplier_id = (supplier.get("name") or supplier.get("gln") or text(supplier)) if supplier is not None else None
        group_id = group.get("id") or group.get("ID") or ""
        headlines = ("ProductName", "Spec", "Brand") if old else ("Name", "Specifications", "Brand")
        group_evidence = [text(node) for field in headlines if (node := group.find("{*}" + field)) is not None]
        headers = {}
        for node in group.iter():
            if node.get("headerId") and tag(node) == "ArticleTableHeader":
                headers[node.get("headerId")] = child_text(node, "Name")
            if old and tag(node) == "Header" and node.get("ID"):
                headers[node.get("ID")] = text(node)
        paths = ".//{*}ProductDetail" if old else "{*}Articles/{*}Article"
        for node in group.findall(paths):
            ordinal += 1
            ident = child_text(node, "ProductNumber" if old else "ArticleNumber")
            if not ident:
                yield {"source": source, "ordinal": ordinal, "product_id": None}
                continue
            evidence = [child_text(node, "ProductDescription" if old else "Description"), *group_evidence]
            for prop in node.iter():
                key = prop.get("header") if tag(prop) == "Property" else prop.get("ID") if old and tag(prop) == "Value" else None
                if key in headers and headers[key]:
                    value = text(prop) if old else child_text(prop, "Value")
                    if value:
                        evidence.append(f"{headers[key]}: {value}")
            gtin = child_text(node, "ProductGTIN" if old else "ArticleGtin")
            locale = language(metadata.get("language", ""))
            group_evidence_key = sha256(f"{supplier_id}|{group_id}".encode()).hexdigest()[:20]
            yield {"source": source, "ordinal": ordinal, "product_id": ident, "supplier_id": supplier_id,
                   "manufacturer": supplier_id or "", "gtin": gtin, "group_id": group_evidence_key,
                   "evidence": {locale: " | ".join(dict.fromkeys(filter(None, evidence)))[:1800]},
                   "annotations": []}


TABLE_IDS = ("supplierarticlenumber", "supplieraid", "supplierpid", "artikelnummer",
             "articlenumber", "articleid", "articleno", "productid", "ordercode", "bestellnummer",
             "artikelnr", "artikelnummerarticleno", "modelidentifier")
TABLE_TEXT = {"description", "descriptionshort", "descriptionlong", "name", "articlename", "productname",
              "artikelbezeichnung", "kurztext", "langtext", "type", "brand", "specificationheader",
              "specificationfooter", "hersteller", "bezeichnung", "specification", "kurztext1", "langtext1",
              "artikelbezeichnung1", "articlename1", "productnaam", "proname", "shorttext1", "longtext1"}


def header_key(value):
    return "".join(char.casefold() for char in str(value or "") if char.isalnum())


def explicit_source_locale(source):
    markers = re.findall(r"(?:^|[_-])(deu|de|eng|en|dut|nld|nl|fr|fra)(?:[_.-]|$)",
                         source.casefold())
    return language(markers[0]) if len(markers) == 1 else ""


def table_records(rows, source, locale=""):
    from itertools import islice
    locale = locale or explicit_source_locale(source.partition("!")[0])
    fields = []
    id_column = None
    start = 0
    rows = iter(rows)
    for start, row in enumerate(islice(rows, 20), 1):
        fields = [header_key(value) for value in row]
        id_column = next((fields.index(key) for key in TABLE_IDS if key in fields), None)
        if id_column is not None:
            break
    if id_column is None:
        raise ValueError("No recognized product ID column")
    for ordinal, row in enumerate(rows, start + 1):
        values = {field: str(value).strip() for field, value in zip(fields, row) if value is not None and field}
        raw_id = row[id_column] if id_column < len(row) else None
        if type(raw_id) is float and raw_id.is_integer():
            raw_id = int(raw_id)
        ident = str(raw_id).strip() if raw_id is not None else ""
        if not ident:
            continue
        evidence = [value for key, value in values.items() if key in TABLE_TEXT and value]
        for key, name in values.items():
            if key.startswith("header") and key[6:].isdigit() and name and (value := values.get("value" + key[6:])):
                evidence.append(f"{name}: {value} {values.get('unit' + key[6:], '')}".strip())
        supplier = values.get("suppliername") or values.get("suppliergln")
        yield {"product_id": ident, "supplier_id": supplier, "source": source, "ordinal": ordinal,
               "group_id": values.get("articlegroupid") or ident,
               "gtin": values.get("supplierarticlegtin", ""), "manufacturer": supplier or "",
               "evidence": {locale: " | ".join(dict.fromkeys(evidence))[:1800]}, "annotations": []}


def delimited_records(stream, source, locale=""):
    from csv import reader

    sample = stream.peek(8192)[:8192]
    encoding = "utf-16" if sample.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    if encoding == "utf-8-sig":
        try:
            sample.decode(encoding)
        except UnicodeDecodeError as error:
            if error.reason != "unexpected end of data":
                encoding = "cp1252"
    sample_text = sample.decode(encoding, errors="replace")
    first = sample_text.splitlines()[0] if sample_text else ""
    delimiter = max(("\t", ";", ","), key=first.count)
    if first.count(delimiter) == 0:
        raise ValueError("No recognized delimiter in the table header")
    # TextIOWrapper preserves CSV multiline fields and original row boundaries.
    from io import TextIOWrapper
    with TextIOWrapper(stream, encoding=encoding, errors="replace", newline="") as decoded:
        yield from table_records(reader(decoded, delimiter=delimiter), source, locale)


def xml_rows(stream, source, metadata):
    preview = stream.peek(8192).lstrip(b"\xef\xbb\xbf \r\n\t")
    if re.search(rb"<(?:\w+:)?WebShop(?:XML|\s|>)", preview, re.IGNORECASE):
        yield from webshop_rows(stream, source, metadata)
    else:
        yield from product_rows(stream, source, metadata)


def load_catalogs(paths):
    """Use official translated captions with matching release definitions."""
    versions = {}
    for path in sorted(paths, key=lambda p: ("METRIC-EI-" not in p.name and "EINL" not in p.name, p.name)):
        version, tables = catalog(path)
        if version not in versions:
            versions[version] = tables
            continue
        primary = versions[version]
        for kind, entries in tables.items():
            for code, entry in entries.items():
                if code not in primary.get(kind, {}):
                    continue
                target = primary[kind][code]
                for field in ("labels", "symbols"):
                    for locale, value in entry.get(field, {}).items():
                        if value:
                            target.setdefault(field, {}).setdefault(locale, value)
                if kind == "Class":
                    target["synonyms"] = list(dict.fromkeys(target["synonyms"] + entry["synonyms"]))

    # Historical names are retrieval captions only. Code, units and applicability
    # still come exclusively from the requested release.
    translations = defaultdict(dict)
    for tables in versions.values():
        for kind, entries in tables.items():
            for code, entry in entries.items():
                english = entry["labels"].get("EN")
                if english:
                    translations[(kind, code, english)].update(
                        {lang: name for lang, name in entry["labels"].items() if name and lang != "EN"})
    for tables in versions.values():
        for kind, entries in tables.items():
            for code, entry in entries.items():
                for locale, name in translations.get((kind, code, entry["labels"].get("EN")), {}).items():
                    entry["labels"].setdefault(locale, name)
    return versions

def datanorm_records(path):
    with path.open("r", encoding="cp850", newline="") as stream:
        if not stream.readline(65536).startswith("V"):
            raise ValueError("Missing DATANORM catalog header")
        for ordinal, line in enumerate(stream, 2):
            if not line.startswith(("A;N;", "A;A;")):
                continue
            cells = line.rstrip("\r\n").split(";")
            if len(cells) < 6 or not cells[2]:
                yield {"source": path.name, "ordinal": ordinal, "product_id": None,
                       "input_error": "malformed_datanorm_article"}
                continue
            yield {"product_id": cells[2], "supplier_id": None, "source": path.name, "ordinal": ordinal,
                   "group_id": cells[2], "gtin": "", "manufacturer": "",
                   "evidence": {"de": " | ".join(filter(None, cells[4:6]))}, "annotations": []}


def spreadsheet_records(path):
    from contextlib import closing

    if path.suffix.lower() == ".xlsx":
        import openpyxl
        from .epbd import epbd_records, is_epbd

        with closing(openpyxl.load_workbook(path, read_only=True, data_only=True, keep_links=False)) as book:
            if is_epbd(book):
                yield from epbd_records(book, path)
                return
            for sheet in book:
                locator = f"{path.name}!{sheet.title}"
                yield from table_or_error(sheet.iter_rows(values_only=True), locator)
    else:
        import xlrd
        try:
            book = xlrd.open_workbook(path, on_demand=True)
        except xlrd.XLRDError as error:
            raise ValueError("Invalid legacy workbook") from error
        try:
            for sheet in book.sheets():
                locator = f"{path.name}!{sheet.name}"
                yield from table_or_error((sheet.row_values(index) for index in range(sheet.nrows)), locator)
        finally:
            book.release_resources()


def table_or_error(rows, locator):
    try:
        yield from table_records(rows, locator)
    except ValueError as error:
        yield {"source": locator, "ordinal": None, "product_id": None, "input_error": str(error)}


PRICE_ROW = re.compile(r"\s*(\S(?:.*?\S)?)\s{2,}(\d{6})\s{2,}([\d.]+,\d{2})(?=\s|$)")


def pdf_records(path):
    """Read supported PDF tables with explicit article identifiers."""
    import pymupdf

    from .pdf_products import knipex_rows, reyher_rows, skf_rows, wurth_metric_bolt_rows

    supported = False
    seen_parts = set()
    try:
        document = pymupdf.open(path)
    except (RuntimeError, ValueError) as error:
        raise ValueError("Cannot open PDF catalog") from error
    with document:
        front = " ".join(document[index].get_text() for index in range(min(3, len(document))))
        skf = "SKF Group" in front or "skf.com" in front.lower()
        reyher = "reyher" in front.lower()
        wurth = "würth canada" in front.casefold() and "master catalogue" in front.casefold()
        for page in document:
            text = page.get_text(sort=True)
            if reyher and "Abmessungen" in text and "GTIN" in text:
                reader = reyher_rows
            elif skf and "Principal dimensions" in text and "Designations" in text:
                reader = skf_rows
            elif "4003773" in text and "part no." in text.casefold():
                reader = knipex_rows
            elif wurth and "METRIC HEX BOLTS" in text and "Dia-Thread Pitch (d)" in text:
                reader = wurth_metric_bolt_rows
            else:
                reader = None
            if reader:
                for row in reader(page, path):
                    supported = True
                    if row["product_id"] not in seen_parts:
                        seen_parts.add(row["product_id"])
                        yield row
            text_lines = text.splitlines()
            headers = [index for index, line in enumerate(text_lines)
                       if "Artikelbezeichnung" in line and "Art.-Nr." in line and "Preis (€)" in line]
            if not headers:
                continue
            supported = True
            for line_number, line in enumerate(text_lines[headers[0] + 1:], headers[0] + 2):
                for column, match in enumerate(PRICE_ROW.finditer(line), 1):
                    title, ident, _ = match.groups()
                    source = f"{path.name}!page={page.number + 1},column={column}"
                    yield {"product_id": ident, "supplier_id": None, "source": source, "ordinal": line_number,
                           "group_id": ident, "gtin": "", "manufacturer": "", "evidence": {"de": title},
                           "annotations": []}
    if not supported:
        raise ValueError("PDF layout has no supported article-number table")
