"""Present distinct official family fields for otherwise identical model choices."""

from collections import defaultdict
import json
from unittest.mock import patch

from baseline import LETTERS
import hill_department_collision_compare as comparison
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import HIERARCHY_FIELDS
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal


def explicit_group_label(text, locale):
    key = literal(HIERARCHY_FIELDS[locale][2])
    fields = [chunk.partition(": ") for chunk in text.split(" | ")]
    values = {literal(value) for field, separator, value in fields if separator and value and literal(field) == key}
    return next(iter(values)) if len(values) == 1 else None


def named_labels(messages, menu, catalog, language):
    body = json.loads(messages[-1]["content"])
    preferred = language if language != "und" else "nl-NL"
    options = defaultdict(list)
    for symbol, path in zip(LETTERS, menu):
        locale = catalog.language(preferred, path)
        if locale in HIERARCHY_FIELDS:
            branch, section, family, item = catalog.labels(path, locale)
            options[locale, literal(item)].append((symbol, path, branch, section, family, item))
    changed = False
    for (locale, _), same_caption in options.items():
        group = explicit_group_label(body["article"], locale)
        if not group or len({path.rpartition("/")[0] for _, path, *_ in same_caption}) < 2:
            continue
        if group not in {literal(entry[4]) for entry in same_caption}:
            continue
        branch_field, section_field, group_field = HIERARCHY_FIELDS[locale]
        for symbol, _, branch, section, family, item in same_caption:
            body["choices"][symbol] = (
                f"{group_field}: {family} | {section_field}: {section} | {branch_field}: {branch} | {item}"
            )
            changed = True
    if not changed:
        return messages
    text = json.dumps(body, ensure_ascii=False).replace("<", "\u003c").replace(">", "\u003e")
    return [*messages[:-1], {**messages[-1], "content": text}]


if __name__ == "__main__":
    with patch.object(comparison, "with_departments", named_labels):
        comparison.main()
