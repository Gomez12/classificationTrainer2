"""Check declared actuation fields before recovering a mechanical cylinder."""

import re

from hardware_operator_choice import competing_operators
from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS


OPERATION_FIELDS = {
    "bediening", "binnenbediening", "buitenbediening", "type bediening",
    "bediening binnenzijde", "bediening buitenzijde", "sluitmechanisme",
}
ELECTRONIC = re.compile(
    r"\b(?:elektroni\w*|mechatroni\w*|rfid|transponder\w*|badge\w*|"
    r"contactloos|contactloze|gemotoriseer\w*)\b"
)


def supports_mechanical_operation(fields):
    sold_fields = TITLE_FIELDS | DESCRIPTION_FIELDS | OPERATION_FIELDS | {"soort profielcilinder"}
    if any(ELECTRONIC.search(text) for name in sold_fields for text in fields.get(name, ())):
        return False
    return not any(competing_operators(text) for name in OPERATION_FIELDS for text in fields.get(name, ()))
