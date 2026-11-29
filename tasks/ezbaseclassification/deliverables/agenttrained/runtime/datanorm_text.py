"""Reassemble the continuous short title used by the verified ABB export layout."""

import re


ABB_CONTINUOUS_TITLE = re.compile(
    r"V [0-9]{6}ABB AG {2,}Geschaeftsbereich Elektrifizierung {2,}"
    r"Katalog [0-9]{4} mit Preisen {2,}04EUR *"
)


def has_continuous_title(preamble):
    return ABB_CONTINUOUS_TITLE.fullmatch(preamble.rstrip("\r\n")) is not None


def title_fields(first, second, *, continuous):
    if continuous and len(first) == 40 and second.strip():
        return first + second, ""
    return first, second


def finish_title_token(first, second, *, continuous):
    if not (continuous and len(first) == 40 and first[-1].isalnum() and second and second[0].isalnum()):
        return first, second
    boundary = re.search(r"\s", second)
    end = boundary.start() if boundary else len(second)
    return first + second[:end], second[end:]
