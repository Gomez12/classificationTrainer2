"""Audit quantities whose units agree in the source and trusted translation."""

import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import re

UNIT_FORMS = {
    "mm": r"mm|millimètres?|millimetres?|millimeters?|millimeter",
    "cm": r"cm|centimètres?|centimetres?|centimeters?|zentimeter",
    "m": r"m|mètres?|meters?|metres?|meter",
    "kg": r"kg|kilograms?|kilogrammes?|kilogramm",
    "g": r"g|grams?|grammes?|gramm",
    "l": r"l|liters?|litres?|liter",
    "ml": r"ml|milliliters?|millilitres?|milliliter",
    "m³": r"m³|m3",
    "V": r"v|volts?",
    "N": r"newtons?|n",
    "bar": r"bar",
    "W": r"watts?|w",
    "°C": r"°\s*c",
    "pieces": r"pcs?\.?|pieces?|pièces?|stuks?|st\.|stück|stk\.?",
    "inch": r"inches?|pouces?|zoll|[″\"]",
}
FORMS = [rf"(?P<u{idx}>{forms})" for idx, forms in enumerate(UNIT_FORMS.values())]
QUANTITY = re.compile(r"(?<![\w.,])(?P<number>\d+(?:[.,]\d+)?)\s*(?:" + "|".join(FORMS) +
                      r")(?![\w³²])", re.I)


def quantities(text):
    result = Counter()
    units = tuple(UNIT_FORMS)
    normalized = re.sub(r"(?<=\d)[x×](?=\d)", " × ", text, flags=re.I)
    for match in QUANTITY.finditer(normalized):
        unit = next(units[i] for i in range(len(units)) if match[f"u{i}"])
        value = Decimal(match["number"].replace(",", ".")).normalize()
        result[(value, unit)] += 1
    return result


def audit(rows):
    summary = Counter({"eligible": 0, "all_required": 0, "unexpected_units": 0})
    errors = []
    for row in rows:
        required = quantities(row["text"]) & quantities(row["reference"])
        if not required:
            continue
        actual = quantities(row["translation"])
        missing = required - actual
        extra = actual - (quantities(row["text"]) | quantities(row["reference"]))
        summary.update(eligible=1, all_required=not missing, unexpected_units=bool(extra))
        if missing or extra:
            to_strings = lambda counts: [f"{number} {unit}" for number, unit in counts.elements()]
            errors.append({"group": row["group"], "direction": f'{row["sourcelanguage"]}-{row["targetlanguage"]}',
                           "missing": to_strings(missing), "unexpected": to_strings(extra)})
    return {**summary, "errors": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    raw = json.loads(args.predictions.read_bytes())
    result = {panel: {arm: audit(rows) for arm, rows in arms.items()}
              for panel, arms in raw.items()}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
