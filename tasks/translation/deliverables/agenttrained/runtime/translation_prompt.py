"""Render a validated translation request for the pinned model tokenizer."""

import json
import re


LANGUAGES = {"nl": "Dutch", "fr": "French", "en": "English", "de": "German"}
INSTRUCTION = (
    "Translate the supplied text into the requested target language. Use context to choose terminology. "
    "Preserve meaning, numbers, units, identifiers and placeholders. Output only the translation."
)
PLACEHOLDER = re.compile(r"\{[a-zA-Z_][a-zA-Z_0-9]*\}")
DEMONSTRATION = {
    "nl": "Open de instellingen voor {device_key} en wijzig {display_key}.",
    "fr": "Ouvrez les paramètres de {device_key} et modifiez {display_key}.",
    "en": "Open the settings for {device_key} and change {display_key}.",
    "de": "Öffnen Sie die Einstellungen für {device_key} und ändern Sie {display_key}.",
}


def prompt(tokenizer, request):
    return render(tokenizer, request, INSTRUCTION)


def copy_prompt(tokenizer, request):
    if not PLACEHOLDER.search(request["text"]):
        return prompt(tokenizer, request)
    example = {"text": DEMONSTRATION[request["sourcelanguage"]],
               "translation": DEMONSTRATION[request["targetlanguage"]]}
    instruction = (
        f"{INSTRUCTION} Preserve each placeholder byte for byte, including braces and letter case. "
        f"Example for this direction: {json.dumps(example, ensure_ascii=False)}"
    )
    return render(tokenizer, request, instruction)


def render(tokenizer, request, instruction):
    fields = {key: request[key] for key in ("sourcelanguage", "targetlanguage", "context", "text")}
    for key in ("sourcelanguage", "targetlanguage"):
        fields[key] = LANGUAGES[fields[key]]
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": instruction},
         {"role": "user", "content": json.dumps(fields, ensure_ascii=False)}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
