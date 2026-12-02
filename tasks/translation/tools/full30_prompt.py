"""Select one reviewed translation example from the training corpus."""

from collections import Counter
import json
from math import log
import re

from experiment import INSTRUCTION, LANGUAGES


def words(text):
    return set(re.findall(r"[^\W\d_]{3,}", text.casefold()))


def payload(row):
    return json.dumps({"sourcelanguage": LANGUAGES[row["sourcelanguage"]],
                       "targetlanguage": LANGUAGES[row["targetlanguage"]],
                       "context": row["context"], "text": row["text"]}, ensure_ascii=False)


def example_prompt(examples):
    inventories = {}
    frequencies = Counter()
    for row in examples:
        key = row["sourcelanguage"], row["targetlanguage"]
        source = words(row["text"])
        context = words(row["context"])
        inventories.setdefault(key, []).append((row, source, context))
        frequencies.update(source | context)

    def build(tokenizer, request):
        key = request["sourcelanguage"], request["targetlanguage"]
        source, context = words(request["text"]), words(request["context"])

        def relevance(candidate):
            row, example_source, example_context = candidate
            overlap = source & example_source
            topical = context & example_context
            if not overlap and not topical:
                return 0
            if source == example_source:
                return 0
            return sum(1 / log(2 + frequencies[word]) for word in overlap) + 0.25 * len(topical)

        conversations = [{"role": "system", "content": INSTRUCTION}]
        candidates = inventories[key]
        selected = max(candidates, key=relevance)
        if relevance(selected) > 0:
            conversations.extend([{"role": "user", "content": payload(selected[0])},
                                  {"role": "assistant", "content": selected[0]["reference"]}])
        conversations.append({"role": "user", "content": payload(request)})
        return tokenizer.apply_chat_template(conversations, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)

    return build


DIRECT = {
    "nl": "Vertaal de brontekst naar het Nederlands. Gebruik de context om vaktermen te kiezen. "
          "Behoud de betekenis, getallen, eenheden, identificatoren en placeholders. Geef alleen de vertaling.",
    "fr": "Traduisez le texte source en français. Utilisez le contexte pour choisir la terminologie. "
          "Conservez le sens, les nombres, les unités, les identifiants et les variables. Donnez seulement la traduction.",
    "en": "Translate the source text into English. Use the context to choose technical terms. "
          "Preserve the meaning, numbers, units, identifiers and placeholders. Return only the translation.",
    "de": "Übersetzen Sie den Ausgangstext ins Deutsche. Wählen Sie Fachbegriffe anhand des Kontexts. "
          "Behalten Sie Bedeutung, Zahlen, Einheiten, Kennungen und Platzhalter bei. Geben Sie nur die Übersetzung aus.",
}


def direct_prompt(tokenizer, row):
    source_language = LANGUAGES[row["sourcelanguage"]]
    body = f"Source language: {source_language}\nContext: {row['context']}\nSource text:\n{row['text']}"
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": DIRECT[row["targetlanguage"]]},
         {"role": "user", "content": body}], tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
