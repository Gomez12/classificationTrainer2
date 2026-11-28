"""Measure fixed named hierarchy choice labels in the catalog diagnostic evaluator."""

from unittest.mock import patch

import hill_catalog_model_sweep as sweep
from hill_named_hierarchy_choice_labels import named_labels


reference_conversation = sweep.conversation


def named_conversation(row, menu, instruction, product_type, catalog, **options):
    messages = reference_conversation(row, menu, instruction, product_type, catalog, **options)
    return named_labels(messages, menu, catalog, row["language"])


if __name__ == "__main__":
    with patch.object(sweep, "conversation", named_conversation):
        sweep.main()
