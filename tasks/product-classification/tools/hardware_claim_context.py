"""Detect an option that qualifies the specific subject of a hardware claim."""

import re


WORDS = re.compile(r"\b\w+\b")
SENTENCE_END = re.compile(r"[.!?;]")
CONNECTORS = {
    "aan", "aanduiding", "als", "certificering", "de", "een", "het", "in", "is", "keurmerk",
    "leverbaar", "met", "of", "ook", "te", "uitvoering", "verkrijgbaar", "voor", "wordt", "zijn",
}


def linked_option(text, options, subject):
    for mention in subject.finditer(text):
        for option in options.finditer(text):
            earlier, later = sorted((option, mention), key=lambda match: match.start())
            between = text[earlier.end():later.start()]
            if len(between) <= 45 and not SENTENCE_END.search(between) and set(WORDS.findall(between)) <= CONNECTORS:
                return True
    return False
