"""Build independent qualified titles with consistent and conflicting supplied material."""

from unittest.mock import patch

import hill_physical_variant_panels as base
from hill_material_context import material_value
from hill_reviewed_material_panels import distinct_options, validated_pairs
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import HIERARCHY_FIELDS


def complete_pairs(catalog):
    return {group: valid for group, variants in validated_pairs(catalog).items()
            if (valid := [variant for variant in variants
                          if all(all(catalog.labels(path, variant[0])) for path, _, _ in variant[2])])}


def evidence_case(split, index, shape, catalog, by_section, all_paths, rng, mode, position):
    row = distinct_options(split, index, shape, catalog, by_section, all_paths, rng, mode, position)
    _, locale, _, materials = shape
    values = {path: material_value(value, locale) for path, _, value in materials}
    sold = row["expected"] or row["possible_leaves"][0]
    alternate, = row["required_distractors"]
    title, material, _, description, separate = base.FORMAT[locale]
    levels = catalog.labels(sold, locale)
    fields = [(title, levels[-1]), *zip(HIERARCHY_FIELDS[locale], levels[:3], strict=True)]
    if row["expected"]:
        fields.append((material, values[sold]))
        if mode == "separate offered variant":
            fields.append((description, f"{separate}: {catalog.labels(alternate, locale)[-1]}."))
        scope = "aligned material with named hierarchy"
    else:
        if index % 2 == 0:
            fields.append((material, values[sold]))
        fields.append((material, values[alternate]))
        scope = "conflicting material despite named hierarchy"
    if index % 3 == 1:
        fields.reverse()
    row.update(evidence=" | ".join(f"{key}: {value}" for key, value in fields),
               scope_evidence=scope, training_variant=scope,
               rationale=("Exact article caption, all hierarchy fields and sold material agree." if row["expected"] else
                          "The sold article caption and separately asserted material indicate different physical variants."))
    return row


if __name__ == "__main__":
    with patch.multiple(base, inventory=complete_pairs, article=evidence_case):
        base.main()
