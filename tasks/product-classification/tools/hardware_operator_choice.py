"""Identify a sold cylinder whose mechanical actuation is still an option."""

import re

from hardware_claim_context import SENTENCE_END


CHOICE = re.compile(r"\b(?:of|ofwel|dan wel|respectievelijk)\b")
THUMB_TURN = re.compile(
    r"\b(?:(?:binnen|draai|duim|bedienings|druk|greep)[- ]?)?"
    r"knop(?:cilinder|zijde|model|bediend|bediening|uitvoering)?\b"
)
KEY_OPERATED = re.compile(
    r"\b(?:sleutel(?:zijde|bedien\w*|opening|kern|cilinder|gat)?|"
    r"stift(?:en)?sleutel\w*|keersleutel\w*|binnensleutel\w*)\b"
)


def competing_operators(text):
    for match in CHOICE.finditer(text):
        left = SENTENCE_END.split(text[max(0, match.start() - 55):match.start()])[-1]
        right = SENTENCE_END.split(text[match.end():match.end() + 55])[0]
        if (THUMB_TURN.search(left) and KEY_OPERATED.search(right)
                or KEY_OPERATED.search(left) and THUMB_TURN.search(right)):
            return True
    return False
