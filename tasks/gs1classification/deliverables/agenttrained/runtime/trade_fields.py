"""GDM core field paths, source span parsing, and deterministic integrity checks."""

from decimal import Decimal
import re

GDM_VERSION = "2.18.0"
GDSN_RULES_VERSION = "3.1.37 issue 6"
FIELDS = {
    "67": "/catalogue_item_notification:catalogueItemNotificationMessage/transaction/documentCommand/"
          "catalogue_item_notification:catalogueItemNotification/catalogueItem/tradeItem/gtin",
    "3517": "tradeItemDescriptionModule/tradeItemDescriptionInformation/tradeItemDescription",
    "3541": "tradeItemDescriptionModule/tradeItemDescriptionInformation/brandNameInformation/brandName",
    "3733": "tradeItemMeasurementsModule/tradeItemMeasurements/netContent",
    "3777": "tradeItemMeasurementsModule/tradeItemMeasurements/tradeItemWeight/grossWeight",
}
MEASUREMENT_NAMES = {
    "3733": "Net content of this trade item, the quantity of product inside this package",
    "3777": "Gross weight of this trade item, including all its packaging",
}
UNITS = {"kg": "KGM", "g": "GRM", "ml": "MLT", "l": "LTR"}
MASS = {"GRM": Decimal(1), "KGM": Decimal(1000)}
MEASUREMENT = re.compile(r"(?<![\w.,/+-])([0-9]{1,7}(?:[.,][0-9]{1,4})?)\s*(kg|ml|g|l)\b", re.I)


def valid_gtin(gtin):
    if len(gtin) not in (8, 12, 13, 14) or not gtin.isascii() or not gtin.isdecimal():
        return False
    return any(digit != "0" for digit in gtin) and sum(
        int(digit) * (1 if ix % 2 == 0 else 3) for ix, digit in enumerate(reversed(gtin))
    ) % 10 == 0


def measurement_options(evidence):
    """Surface literal numbers as candidates without deciding what they measure."""
    choices = {}
    for match in MEASUREMENT.finditer(evidence):
        number, unit = match.groups()
        frac = re.split(r"[.,]", number)[-1]
        if len(frac) == 3 and frac != number and int(re.split(r"[.,]", number)[0]):
            # Separators can be decimals or digit grouping.
            continue
        amount = Decimal(number.replace(",", "."))
        if amount <= 0:
            continue
        code = UNITS[unit.casefold()]
        key = f"{amount.normalize():f} {code}"
        start = max(0, match.start() - 70)
        end = min(len(evidence), match.end() + 50)
        choices.setdefault(key, {
            "label": match[0], "value": float(amount) if amount % 1 else int(amount),
            "unit_code": code, "evidence_excerpt": evidence[start:end],
        })
    return choices


def basic_fields(row):
    """Copy explicitly named source fields into their verified GDM definitions."""
    fields = []
    issues = []
    gtin = row.get("gtin")
    if gtin and valid_gtin(gtin):
        fields.append({"bms_id": "67", "value": gtin, "evidence_excerpt": gtin,
                       "source_field": row.get("gtin_source_field", "GTIN")})
    elif gtin:
        issues.append({"kind": "invalid_value", "bms_id": "67", "reason": "invalid_gtin_check_digit_or_format"})
    else:
        issues.append({"kind": "missing_evidence", "bms_id": "67", "reason": "no_source_gtin"})
    for bms_id, values in row.get("explicit_fields", {}).items():
        for value in values:
            fields.append({"bms_id": bms_id, **value})
    for field in fields:
        field["technical_path"] = FIELDS[field["bms_id"]]
    return fields, issues


def check_mass_pair(net, gross, target_market, same_packaging):
    """Evaluate global CIN rule 539 where both comparable amounts are evidence-backed."""
    if target_market is None or target_market == "276" or not same_packaging:
        return None
    if not net or not gross or net["unit_code"] not in MASS or gross["unit_code"] not in MASS:
        return None
    net_grams = Decimal(str(net["value"])) * MASS[net["unit_code"]]
    gross_grams = Decimal(str(gross["value"])) * MASS[gross["unit_code"]]
    return {"rule_id": "539", "version": "3", "status": "passed" if gross_grams >= net_grams else "failed"}
