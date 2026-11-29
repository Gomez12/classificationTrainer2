"""Distinguish compact model identifiers from descriptions in assortment change exports."""

import re


CHANGE_COLUMNS = frozenset({"marke", "produktstatus", "datenänderung", "bestellnummer", "nachfolger", "typ",
                            "eanalt", "ean", "eanvpe1", "listenpreisalt", "listenpreisneu"})
MODEL_IDENTIFIER = re.compile(r"(?=[A-Z0-9._/+-]{4,48}\Z)(?=.*[A-Z])(?=.*[0-9])[A-Z0-9][A-Z0-9._/+-]*")
MODEL_METADATA_FIELDS = frozenset({"ProductId", "Language", "Brand", "Model"})


def compact_model_identifier(value):
    return bool(MODEL_IDENTIFIER.fullmatch(str(value or "").strip()))


def model_code_only(row):
    models = row.get("Model", ())
    return (MODEL_METADATA_FIELDS.issuperset(row) and len(models) == 1
            and compact_model_identifier(models[0]))
