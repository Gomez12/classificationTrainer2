"""Freeze unused same-caption families with valid, absent and conflicting named hierarchy."""

from collections import defaultdict
from unittest.mock import patch

import hill_department_collision_panel as collision
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal


MODES = ("conflicting article group", "caption only", "explicit full hierarchy", "explicit full hierarchy with family title")


def pools(catalog, seed):
    grouped = defaultdict(list)
    for path in catalog.leaves:
        for locale in collision.LANGUAGES:
            levels = catalog.labels(path, locale)
            if all(levels):
                grouped[locale, literal(levels[-1])].append(path)
    return {locale: sorted(((caption, paths) for (tag, caption), paths in grouped.items() if locale == tag
                             and len({collision.family(path) for path in paths}) > 1),
                            key=lambda item: collision.priority(seed, locale, item[0]))
            for locale in collision.LANGUAGES}


def choose_pair(ready, language, options, catalog, mode):
    by_path = {path: tuple(map(literal, catalog.labels(path, language))) for path in options}
    for target in ready:
        for rival in ready:
            if collision.family(target) == collision.family(rival):
                continue
            if mode == "caption only":
                return target, rival, []
            labels = catalog.labels(target, language)
            fields = list(zip(collision.HIERARCHY_FIELDS[language], labels[:3], strict=True))
            if list(by_path.values()).count(by_path[target]) != 1:
                continue
            if mode == "conflicting article group":
                conflicting = catalog.labels(rival, language)[2]
                if literal(conflicting) == literal(labels[2]):
                    continue
                fields.append((collision.HIERARCHY_FIELDS[language][2], conflicting))
            elif mode == "explicit full hierarchy with family title":
                if literal(labels[2]) == literal(labels[-1]):
                    continue
                fields.append((collision.STYLES[language][0], labels[2]))
            return target, rival, fields
    return None


if __name__ == "__main__":
    with patch.multiple(collision, MODE_ORDER=MODES, pools=pools, first_contrast=choose_pair):
        collision.main()
