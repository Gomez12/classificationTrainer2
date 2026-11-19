"""Read consistently named products from normalized evidence fields."""

from unicodedata import normalize


TITLE_FIELDS = {
    "name", "naam", "articlename", "productname", "productnaam", "designation",
    "désignation", "bezeichnung", "article name", "articletext",
}
DESCRIPTION_FIELDS = {"description", "omschrijving", "beschreibung", "omschrijvingartikel"}


def normalized_name(value):
    return " ".join(normalize("NFKC", value).casefold().strip(" .;").split())


def named_fields(evidence):
    titles, descriptions = set(), set()
    for item in evidence.split(" | "):
        field, separator, value = item.partition(": ")
        if not separator:
            continue
        name = field.casefold()
        if name in TITLE_FIELDS:
            titles.add(normalized_name(value))
        elif name in DESCRIPTION_FIELDS:
            descriptions.add(normalized_name(value))
    return titles, descriptions
