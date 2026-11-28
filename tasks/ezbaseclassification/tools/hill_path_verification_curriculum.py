"""Freeze source-shaped accept/reject pairs for a separate catalog verifier."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from breadth_datasets import make_exact
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_scale import parse_batch
import hill_department_collision_panel as collision
from hill_evaluate import verify_checkpoint
from hill_model import assert_inputs
from hill_named_hierarchy_confirmation import choose_pair, pools
from hill_named_hierarchy_material_panel import complete_pairs
from hill_physical_variant_panels import select
from teacher import FOLDER, RELEASE, SOURCE_TASK, update_current


def material_examples(available, identities, count, seed):
    findings = select(available, identities, count, seed)
    occupied = {group for group, _, _, _ in findings}
    cases = [(locale, first[0], second[0], (), "same family different material")
             for _, locale, _, (first, second) in findings]
    return cases, occupied


def duplicate_examples(catalog, captions, available, count, seed):
    planned = []
    used, attempted = set(), set()
    lang_counts = Counter()
    entries = [(locale, caption, options) for locale, groups in captions.items() for caption, options in groups]
    order = sorted(entries, key=lambda item: collision.priority(seed, *item[:2]))
    for _ in range(count):
        for language in sorted(collision.LANGUAGES, key=lambda locale: (lang_counts[locale], locale)):
            selected = None
            for locale, caption, options in order:
                if locale != language or (locale, caption) in attempted:
                    continue
                candidates = [path for path in options if collision.family(path) in available - used]
                selected = choose_pair(candidates, locale, options, catalog, "explicit full hierarchy")
                attempted.add((locale, caption))
                if selected:
                    target, foil, scope = selected
                    used.update((collision.family(target), collision.family(foil)))
                    planned.append((locale, target, foil, scope, "same caption distinct catalog scope"))
                    lang_counts[locale] += 1
                    break
            if selected:
                break
        else:
            break
    return planned, used


def author(catalog, examples, split):
    fixtures, options = [], {}
    for index, (locale, target, foil, hierarchy, scope) in enumerate(examples):
        identity = f"path-verification-{split}-{index+1:04d}"
        variant = index % 12 if not hierarchy else 0
        row = make_exact(catalog, target, locale, variant, index, foil)
        if hierarchy:
            row["input"]["attributes"] = dict(hierarchy)
        row.update(id=identity, source="catalog-shaped verification fixtures", scope_evidence=scope)
        fixtures.append(row)
        options[identity] = foil
    return fixtures, options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    sys.path.append(str(SOURCE_TASK / "tools"))
    from runtime.catalog import Catalog
    from runtime.supplier_input import iter_file_products

    catalog = Catalog(ROOT / config["current_catalog"])
    parent = verify_checkpoint(config["adapter"])
    fitted = {event["group"] for event in read_json(parent / "training.json")["events"]}
    protected = set(read_json(ROOT / config["protected_families"])["family_ids"])
    if fitted & protected:
        raise ValueError("Previously held-out class families overlap the fitted adapter")
    material, captions = complete_pairs(catalog), pools(catalog, config["seed"])
    used = set(config["protected_exclusions"])
    details = {}
    for number, (split, quota) in enumerate(config["quotas"].items()):
        allowed = fitted if split == "training" else protected
        seed = config["seed"] + number
        types, material_groups = material_examples(material, allowed - used, quota["material"], seed)
        similar, caption_groups = duplicate_examples(catalog, captions, allowed - used - material_groups,
                                                     quota["caption"], seed)
        planned = types + similar
        occupied = material_groups | caption_groups
        if len(types) != quota["material"] or len(similar) != quota["caption"] or used & occupied:
            raise ValueError(f"Insufficient distinct audited families for the {split} verifier split")
        used.update(occupied)
        Random(seed).shuffle(planned)
        fixtures, alternatives = author(catalog, planned, split)
        rejected = Counter()
        cases = []
        with TemporaryDirectory(dir=FOLDER, prefix="verification-source-") as temporary:
            for _, row in parse_batch(fixtures, catalog, iter_file_products, Path(temporary), rejected):
                foil = alternatives[row["id"]]
                if foil == row["expected"] or foil not in catalog.nodes:
                    raise ValueError("A negative verification proposal is not a distinct catalog leaf")
                cases.append({**row, "accepted": row["expected"], "rejected": foil,
                              "contrast_group": collision.family(foil)})
        if len(cases) != len(planned) or rejected:
            raise ValueError("The exported verification corpus lost required product evidence")
        descriptor = persist(FOLDER / f"{config['id']}-{split}-pairs.jsonl.gz", cases)
        details[split] = {"panel": descriptor, "groups": len(occupied), "training_eligible": split == "training",
                          "locales": Counter(row["fixture_language"] for row in cases),
                          "formats": Counter(row["format"] for row in cases),
                          "scope": Counter(row["scope_evidence"] for row in cases)}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"catalog": catalog.version, "panels": details, "seconds": monotonic() - started})
    update_current(phase="Froze independent source-shaped path verification pairs",
                   hill_metrics={name: value["panel"]["records"] for name, value in details.items()},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
