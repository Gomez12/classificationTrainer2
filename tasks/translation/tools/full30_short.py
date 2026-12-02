"""Expand reviewed abbreviations in known compact catalog text."""

import re

ABBREVIATIONS = {
    "nl": {"v.": "voor", "m.": "met", "z.": "zonder", "verz.": "verzinkt",
           "incl.": "inclusief", "st.": "stuks", "rubb.": "rubber", "metr.": "metrisch"},
    "fr": {"p.": "pour", "incl.": "inclus", "pce.": "pièce", "pcs.": "pièces"},
    "en": {"w/": "with", "incl.": "including", "excl.": "excluding", "pcs": "pieces"},
    "de": {"f.": "für", "m.": "mit", "o.": "ohne", "verz.": "verzinkt",
           "Stk.": "Stück", "metr.": "metrisch", "inkl.": "einschließlich"},
}


def expand_short(row):
    text = row["text"]
    if "\n" in text or len(text) > 180:
        return text
    rules = {word.casefold(): expanded for word, expanded in ABBREVIATIONS[row["sourcelanguage"]].items()}
    pattern = r"(?<![\w/])(" + "|".join(re.escape(word) for word in rules) + r")(?=\W|$)"

    def replace(match):
        word = match[0].casefold()
        if word == "m." and re.search(r"\d\s*$", text[:match.start()]):
            return match[0]
        return rules[word]

    return re.sub(pattern, replace, text, flags=re.IGNORECASE)
