"""Include the frozen localized title fields in the material-guard experiment."""

from unittest.mock import patch

import hill_f16_material_guard_replay as replay
from hill_material_context import FORMAT
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import AssortmentFields


class LocalizedAssortmentFields(AssortmentFields):
    def __init__(self, catalog, title_fields, description_fields):
        source_titles = {fields[0] for fields in FORMAT.values()}
        super().__init__(catalog, set(title_fields) | source_titles, description_fields)


if __name__ == "__main__":
    with patch.object(replay, "AssortmentFields", LocalizedAssortmentFields):
        replay.main()
