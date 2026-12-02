"""Read article tables whose headings and identifier columns are identifiable."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class TextSpan:
    x: float
    y: float
    size: float
    text: str
    bold: bool
    block: int


def spans(page):
    import pymupdf

    for number, block in enumerate(page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]):
        for line in block.get("lines", ()):
            for span in line["spans"]:
                if text := " ".join(span["text"].split()):
                    left, top, _, _ = span["bbox"]
                    yield TextSpan(left, top, span["size"], text, "bold" in span["font"].casefold(), number)


def valid_gtin13(text):
    if len(text) != 13 or not text.isascii() or not text.isdigit():
        return False
    total = sum(int(char) * (1 if offset % 2 == 0 else 3) for offset, char in enumerate(text))
    return total % 10 == 0


KNIPEX_EAN_PREFIX = "4003773"
KNIPEX_PART = re.compile(r"\d{2}(?:\s+[A-Z0-9]{2}){1,3}\s+[A-Z0-9]{2,4}(?:\s+[A-Z0-9.-]{1,6}){0,2}")
METRIC_SIZE = re.compile(r"\d+(?:[.,]\d+)?")
REPLACEMENT = re.compile(r"\b(?:spare|replacement)\b|\brepair\s+kit\b", re.I)


def same_column(span, header, tolerance=7):
    return abs(span.x - header.x) <= tolerance


def article_row(page, path, table, ordinal, ident, evidence, group, gtin, supplier, locale="en"):
    return {"product_id": ident, "supplier_id": supplier, "manufacturer": supplier,
            "source": f"{path.name}!page={page.number + 1},table={table}", "ordinal": ordinal,
            "group_id": group, "gtin": gtin, "evidence": {locale: evidence}, "annotations": []}


def knipex_rows(page, path):
    text = list(spans(page))
    headers = sorted((s for s in text if s.text.casefold() == "part no."), key=lambda s: (s.y, s.x))
    if not headers:
        return
    ean_prefixes = [s for s in text if s.text.rstrip("-–") == KNIPEX_EAN_PREFIX]
    titles_by_block = {}
    for span in text:
        if span.bold and span.size >= 16 and any(c.isalpha() for c in span.text):
            titles_by_block.setdefault(span.block, []).append(span)
    potential_titles = []
    for lines in titles_by_block.values():
        first, *rest = sorted(lines, key=lambda s: (s.y, s.x))
        title = " ".join([first.text, *(line.text for line in rest if same_column(line, first, 7))])
        potential_titles.append(TextSpan(first.x, first.y, first.size, title, first.bold, first.block))
    for table, header in enumerate(headers, 1):
        prefix = next((s for s in ean_prefixes if header.x < s.x < header.x + 120 and abs(s.y - header.y) < 3), None)
        if prefix is None:
            continue
        candidates = [s for s in potential_titles if s.y < header.y and same_column(s, header, 15)]
        if not candidates:
            continue
        title = max(candidates, key=lambda s: s.y)
        endings = [s.y for s in potential_titles + headers if s.y > header.y + 4 and same_column(s, header, 15)]
        end = min(endings, default=page.rect.height)
        possible_parts = sorted((s for s in text if header.y + 3 < s.y < end and same_column(s, header, 10)
                                 and s.bold and KNIPEX_PART.fullmatch(s.text)), key=lambda s: s.y)
        size_header = next((s for s in text if s.text == "mm" and prefix.x < s.x < prefix.x + 50
                            and abs(header.y - s.y) <= 3), None)
        for ordinal, part in enumerate(possible_parts, 1):
            matches = {KNIPEX_EAN_PREFIX + s.text for s in text if abs(s.y - part.y) <= 2.4 and s.text.isdigit()
                       and same_column(s, prefix, 8) and valid_gtin13(KNIPEX_EAN_PREFIX + s.text)}
            if len(matches) != 1:
                continue
            gtin, = matches
            size = next((s.text for s in text if size_header and same_column(s, size_header, 7)
                         and abs(s.y - part.y) <= 2.4 and METRIC_SIZE.fullmatch(s.text)), None)
            group = "knipex:" + " ".join(part.text.split()[:2])
            descriptions = [s.text for s in text if s.x > prefix.x + 30 and abs(s.y - part.y) <= 2.4
                            and REPLACEMENT.search(s.text)]
            if descriptions:
                evidence = f"{descriptions[0]} | Compatible catalogue family: {title.text}"
            else:
                evidence = f"{title.text} | Catalogue size: {size} mm" if size else title.text
            yield article_row(page, path, table, ordinal, part.text, evidence, group, gtin, "KNIPEX")


BEARING_TITLE = re.compile(r"^[.\d\s]*((?:[^.\n]{4,75})\bbearings)\s*$", re.I)
BEARING_IDS = re.compile(r"(?:[A-Z]{1,5}[ -])?\d{2,7}(?:/\d{1,5})?(?:[- ]?[A-Z0-9]{1,9}){0,3}")


def bearing_series(ident):
    core = re.search(r"\d{2,7}", ident)
    if core is None:
        return ident
    number = core.group()
    return ident[:core.start()] + (number[:-2] or number)


def skf_rows(page, path):
    text = list(spans(page))
    headings = [(s, match.group(1)) for s in text if s.y < 90 and (match := BEARING_TITLE.fullmatch(s.text))
                and any(term in match.group(1).casefold() for term in ("ball", "roller", "needle"))]
    if not headings:
        return
    _, title = min(headings, key=lambda pair: pair[0].y)
    for table, header in enumerate((s for s in text if s.text == "Designations"), 1):
        if not any(s.text == "Principal dimensions" and abs(s.y - header.y) <= 3 for s in text):
            continue
        dimensions = {}
        for axis in ("d", "D", "B"):
            nearby = [s for s in text if s.text == axis and header.y < s.y <= header.y + 48
                      and s.x < header.x - 190]
            if len(nearby) == 1:
                dimensions[axis] = nearby[0]
        if "d" not in dimensions or "D" not in dimensions:
            continue
        start = max(axis.y for axis in dimensions.values()) + 17
        designations = sorted((s for s in text if s.y > start and same_column(s, header, 4)
                               and BEARING_IDS.fullmatch(s.text)), key=lambda s: s.y)
        bore = None
        for ordinal, ident in enumerate(designations, 1):
            matching = {}
            for key, axis in dimensions.items():
                values = {s.text for s in text if abs(s.y - ident.y) < 1 and same_column(s, axis, 3)
                          and METRIC_SIZE.fullmatch(s.text)}
                if len(values) == 1:
                    matching[key], = values
            if "d" in matching:
                bore = matching["d"]
            outer = matching.get("D")
            if bore is None or outer is None or float(bore.replace(",", ".")) >= float(outer.replace(",", ".")):
                continue
            evidence = f"{title} | Inner diameter: {bore} mm | Outer diameter: {outer} mm"
            if width := matching.get("B"):
                evidence += f" | Bearing width: {width} mm"
            group = f"skf:{title.casefold()}:{bearing_series(ident.text)}"
            yield article_row(page, path, table, ordinal, ident.text, evidence, group, "", "SKF")


REYHER_ARTICLE = re.compile(r"Artikel\s+(\d{5})", re.I)


def reyher_rows(page, path):
    text = list(spans(page))
    headings = [s for s in text if s.bold and s.size >= 16 and any(c.isalpha() for c in s.text)]
    markers = [(s, match[1]) for s in text if (match := REYHER_ARTICLE.fullmatch(s.text))]
    headers = sorted((s for s in text if s.text == "Abmessungen"), key=lambda s: (s.y, s.x))
    for table, dimension in enumerate(headers, 1):
        gtin = next((s for s in text if s.text == "GTIN" and 135 < s.x - dimension.x < 180
                     and abs(s.y - dimension.y) <= 1), None)
        if gtin is None:
            continue
        previous = [(s, code) for s, code in markers if 0 < dimension.y - s.y < 270]
        if not previous:
            continue
        marker, code = max(previous, key=lambda pair: pair[0].y)
        family = [s for s in headings if 0 < marker.y - s.y < 125 and same_column(s, marker, 10)]
        if not family:
            continue
        title = max(family, key=lambda s: s.y)
        description = [s for s in text if title.y < s.y < marker.y and s.size >= 13 and same_column(s, title, 8)]
        title_text = " ".join([title.text, *(s.text for s in sorted(description, key=lambda s: s.y))])
        stops = [s.y for s in headings + headers if s.y > dimension.y + 3]
        end = min(stops, default=page.rect.height)
        dimensions = sorted((s for s in text if dimension.y + 8 < s.y < end and same_column(s, dimension, 5)
                             and any(c.isdigit() for c in s.text)), key=lambda s: s.y)
        for ordinal, size in enumerate(dimensions, 1):
            digits = [s for s in text if gtin.x - 2 < s.x < gtin.x + 85
                      and 26 < s.y - size.y < 31 and s.text.replace(" ", "").isdigit()]
            identifier = "".join(s.text.replace(" ", "") for s in sorted(digits, key=lambda s: s.x))
            if not valid_gtin13(identifier):
                continue
            evidence = f"{title_text} | Abmessung: {size.text}"
            yield article_row(page, path, table, ordinal, identifier, evidence,
                              f"reyher:{code}", identifier, "REYHER", "de")


WURTH_METRIC_BOLTS = re.compile(r"METRIC HEX BOLTS(?: CONT\.)?")
WURTH_BOLT_ARTICLE = re.compile(r"(\d{3}\.\d{1,3}\.{1,2}\d{1,3})\*?")
WURTH_BOLT_FINISHES = {
    "Steel 8.8, Clear Zinc": "Steel | Property class: 8.8 | Surface protection: Clear zinc",
    "Steel 8.8, Yellow Zinc": "Steel | Property class: 8.8 | Surface protection: Yellow zinc",
    "Steel 10.9, Bare": "Steel | Property class: 10.9 | Surface protection: Bare",
    "Steel 10.9, Yellow Zinc": "Steel | Property class: 10.9 | Surface protection: Yellow zinc",
    "A2 Stainless": "A2 stainless steel",
}


def wurth_metric_bolt_rows(page, path):
    text = list(spans(page))
    headings = [span for span in text if span.bold and span.size >= 16]
    if len(headings) != 1 or not WURTH_METRIC_BOLTS.fullmatch(headings[0].text):
        return
    title = headings[0]
    table_starts = sorted(
        (span for span in text if span.y > title.y and span.text == "Dia-Thread Pitch (d)"),
        key=lambda span: (span.y, span.x),
    )
    for table, start in enumerate(table_starts, 1):
        peers = [span.x for span in table_starts if abs(span.y - start.y) <= 1 and span.x > start.x]
        right = min(peers, default=page.rect.width)
        region = [span for span in text if start.x <= span.x < right]
        end = min((span.y for span in table_starts if span.y > start.y + 1), default=page.rect.height)
        length = next((span for span in region if abs(span.y - start.y) <= 1
                       and span.text == "Length (l) mm"), None)
        if length is None:
            continue
        finishes = {}
        for span in region:
            if span.x <= length.x or abs(span.y - start.y) > 4:
                continue
            lines = sorted(
                (line for line in region if 0 < line.y - span.y < 8 and same_column(line, span, 1)),
                key=lambda line: line.y,
            )
            caption = span.text if span.text in WURTH_BOLT_FINISHES else " ".join(
                [span.text, *(line.text for line in lines)]
            )
            if caption in WURTH_BOLT_FINISHES:
                finishes[span] = WURTH_BOLT_FINISHES[caption]
        articles = sorted(
            (span for span in region if start.y + 8 < span.y < end and WURTH_BOLT_ARTICLE.fullmatch(span.text)),
            key=lambda span: (span.y, span.x),
        )
        for ordinal, article in enumerate(articles, 1):
            attributes = [value for header, value in finishes.items() if same_column(article, header, 1)]
            lengths = [span.text for span in region if abs(span.y - article.y) <= 1
                       and same_column(span, length, 1) and METRIC_SIZE.fullmatch(span.text)]
            if len(attributes) != 1 or len(lengths) != 1:
                continue
            ident = WURTH_BOLT_ARTICLE.fullmatch(article.text)[1]
            evidence = f"Metric hex bolt | {attributes[0]} | Length: {lengths[0]} mm"
            series = ident.split(".", 1)[0]
            yield article_row(page, path, table, ordinal, ident, evidence,
                              f"wurth:metric-hex-bolt:{series}", "", "Würth Canada")
