"""Measure the effect of showing the department of every model choice."""

import json
from unittest.mock import patch

from baseline import LETTERS
import hill_department_collision_compare as comparison


def full_path_labels(messages, menu, catalog, language):
    effective = "nl-NL" if language == "und" else language
    body = json.loads(messages[-1]["content"])
    for letter, path in zip(LETTERS, menu):
        locale = catalog.language(effective, path)
        branch = catalog.labels(path, locale)[0]
        if branch:
            body["choices"][letter] = f"{branch} > {body['choices'][letter]}"
    content = json.dumps(body, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
    return [*messages[:-1], {**messages[-1], "content": content}]


if __name__ == "__main__":
    with patch.object(comparison, "with_departments", full_path_labels):
        comparison.main()
