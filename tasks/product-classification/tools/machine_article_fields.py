"""Read physical tool and power evidence from explicit article fields."""

import re

from machine_evidence import AIR, BATTERY, COMBUSTION, MAINS, MAINS_VOLTAGES, VOLTAGE
from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS


POWER_FIELDS = {"alimentation", "tension", "tension (v)", "spannung", "voltage", "spanning", "aandrijving",
                "power source", "type d'alimentation", "alimentation courant", "energieversorgung", "stromversorgung"}
PART_OR_HOST = re.compile(r"\b(?:accessoir\w*|toebehoren|replacement|part for|adapter|adaptor|ersatzteil|zubehör|"
                          r"compatible\w*|compatibel\w*|suitable for|fits only|seulement pour|"
                          r"pièce de rechange|behuizing|housing|filterelement|bodemplaat)\b", re.I)
CORDLESS = re.compile(r"\b(?:sans fil|kabellos|snoerloos|draadloos|batteriebetrieben)\b", re.I)


def collect(evidence):
    names, article, specifications, declared = [], [], [], []
    for segment in evidence.split(" | "):
        key, marker, value = segment.partition(": ")
        if not marker:
            continue
        key = key.casefold()
        if key in TITLE_FIELDS:
            names.append(value[:140])
        elif key in DESCRIPTION_FIELDS:
            article.append(value[:220])
        elif key.startswith(("specification", "specificatie")):
            specifications.append(value[:200])
        elif key in POWER_FIELDS:
            normalized = value[:64]
            if key in {"tension (v)", "voltage", "spanning", "spannung"} and re.fullmatch(r"[0-9]{1,3}(?:[.,][0-9]+)?", normalized.strip()):
                normalized = f"{normalized} V"
            declared.append(normalized)
    return names, article, specifications, declared


def supported_power(names, article, declared):
    context = " ".join([*names, *article, *declared]).casefold()
    measured = {float(token.replace(",", ".")) for token in VOLTAGE.findall(context)}
    return {group for group, found in (
        ("battery", BATTERY.search(context) or CORDLESS.search(context)),
        ("mains", MAINS.search(context) or bool(measured & MAINS_VOLTAGES)),
        ("air", AIR.search(context)),
        ("combustion", COMBUSTION.search(context)),
    ) if found}
