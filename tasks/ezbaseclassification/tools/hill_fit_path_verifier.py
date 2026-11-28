"""Adapt a separate verifier on equally supported and unsupported single-path proposals."""

import json
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

import hill_department_collision_fit as fit
from hill_verify_proposed_native_path import INSTRUCTION


def verification_messages(row, menu, instruction, _product_type, catalog):
    path, = menu
    requested = row.get("choice_locale", row["language"])
    locale = catalog.language("nl-NL" if requested == "und" else requested, path)
    labels = catalog.labels(path, locale)
    body = json.dumps({"article": row["evidence"], "choices": {"A": " > ".join(labels)}}, ensure_ascii=False)
    return [{"role": "system", "content": instruction}, {"role": "user", "content": body}]


def verify_pair_families(cases, inherited, protected):
    if inherited & protected:
        raise ValueError("The inherited adapter contains protected evaluation families")
    pairs = defaultdict(list)
    for case in cases:
        pairs[case["pair_id"]].append(case)
    if len(cases) != len({case["id"] for case in cases}):
        raise ValueError("Verifier training contains repeated fixture IDs")
    occupied = set()
    for rows in pairs.values():
        if len(rows) != 2:
            raise ValueError("Verifier training needs both proposals for each source article")
        accepted, = [case for case in rows if case["expected"]]
        rejected, = [case for case in rows if case["expected"] is None]
        plus, = accepted["menu"]
        minus, = rejected["menu"]
        groups = {path.rpartition("/")[0] for path in (plus, minus)}
        if (groups & occupied or groups - inherited or plus == minus or accepted["expected"] != plus
                or accepted["group"] != rejected["group"] or accepted["group"] != plus.rpartition("/")[0]
                or accepted["evidence"] != rejected["evidence"] or accepted["language"] != rejected["language"]):
            raise ValueError("The verification pair crosses an occupied or protected family")
        occupied.update(groups)


if __name__ == "__main__":
    with patch.multiple(fit, LETTERS="A", PROMPT=SimpleNamespace(read_text=lambda: INSTRUCTION),
                        verify_training_families=verify_pair_families, conversation=verification_messages):
        fit.main()
