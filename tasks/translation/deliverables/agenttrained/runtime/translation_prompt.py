"""Render a validated translation request for the pinned model tokenizer."""

import json


LANGUAGES = {"nl": "Dutch", "fr": "French", "en": "English", "de": "German"}
INSTRUCTION = (
    "Translate the supplied text into the requested target language. Use context to choose terminology. "
    "Preserve meaning, numbers, units, identifiers and placeholders. Output only the translation."
)


def prompt(tokenizer, request):
    fields = {key: request[key] for key in ("sourcelanguage", "targetlanguage", "context", "text")}
    for key in ("sourcelanguage", "targetlanguage"):
        fields[key] = LANGUAGES[fields[key]]
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": INSTRUCTION},
         {"role": "user", "content": json.dumps(fields, ensure_ascii=False)}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
