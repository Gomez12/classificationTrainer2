"""Freeze multilingual examples of catalog captions shared across departments."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
import sys
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs, bounded_stop
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import HIERARCHY_FIELDS
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, PROGRESS, RELEASE, update_current


LANGUAGES = tuple(HIERARCHY_FIELDS)
MODE_ORDER = ("inconsistent department and section", "caption only", "explicit department", "explicit section")
STYLES = {
    "nl-NL": ("Name", "Description", "Per stuk geleverd."),
    "de": ("Artikelname", "Beschreibung", "Einzeln geliefert."),
    "en": ("Name", "Description", "Supplied individually."),
    "fr": ("Nom", "Description", "Livré à l’unité."),
}


def priority(seed, *values):
    return sha256("|".join(map(str, (seed, *values))).encode()).digest()


def family(path):
    return path.rpartition("/")[0]


def root(path):
    return path.split("/", 1)[0]


def pools(catalog, seed):
    captions = defaultdict(list)
    for path in catalog.leaves:
        for language in LANGUAGES:
            names = catalog.labels(path, language)
            if all(names):
                captions[language, literal(names[-1])].append(path)
    return {language: sorted(((text, items) for (lang, text), items in captions.items()
                              if lang == language and len({root(path) for path in items}) > 1),
                             key=lambda entry: priority(seed, language, entry[0])) for language in LANGUAGES}


def cues(target, rival, language, options, catalog, mode):
    values = [catalog.labels(path, language) for path in options]
    target_labels, rival_labels = catalog.labels(target, language), catalog.labels(rival, language)
    department, section, _ = HIERARCHY_FIELDS[language]
    if mode == "explicit department" and sum(literal(labels[0]) == literal(target_labels[0]) for labels in values) == 1:
        return [(department, target_labels[0])]
    if mode == "explicit section" and sum(literal(labels[1]) == literal(target_labels[1]) for labels in values) == 1:
        return [(section, target_labels[1])]
    if mode == "caption only":
        return []
    if mode == "inconsistent department and section" and not any(
        (literal(labels[0]), literal(labels[1])) == (literal(target_labels[0]), literal(rival_labels[1]))
        for labels in values
    ):
        return [(department, target_labels[0]), (section, rival_labels[1])]
    return None


def select_cases(catalog, named_pools, quotas, seed, unavailable, used_captions):
    drafted = []
    used_families = set(unavailable)
    for language in LANGUAGES:
        for mode in MODE_ORDER:
            wanted = quotas[mode]
            if not wanted:
                continue
            selected = 0
            for caption, options in named_pools[language]:
                if (language, caption) in used_captions:
                    continue
                ready = sorted((path for path in options if family(path) not in used_families),
                               key=lambda path: priority(seed, mode, language, path))
                pair = first_contrast(ready, language, options, catalog, mode)
                if pair is None:
                    continue
                target, rival, typed = pair
                used_families.update((family(target), family(rival)))
                used_captions.add((language, caption))
                drafted.append((language, mode, target, rival, typed))
                selected += 1
                if selected == wanted:
                    break
    return drafted, used_families - unavailable


def first_contrast(ready, language, options, catalog, mode):
    for target in ready:
        for rival in ready:
            if root(target) == root(rival):
                continue
            evidence = cues(target, rival, language, options, catalog, mode)
            if evidence is not None:
                return target, rival, evidence
    return None


def authored(catalog, drafted, split, seed):
    all_paths = tuple(catalog.leaves)
    by_family = defaultdict(list)
    for path in all_paths:
        by_family[family(path)].append(path)
    rng = Random(seed)
    positions = Counter()
    cases = []
    for index, (language, mode, target, rival, cues_for_item) in enumerate(drafted):
        title, description, hint = STYLES[language]
        caption = catalog.labels(target, language)[-1]
        fields = [(title, caption), *cues_for_item]
        if index % 2:
            fields.insert(0, (description, hint))
        if index % 3 == 2:
            fields.reverse()
        evidence = " | ".join(f"{label}: {value}" for label, value in fields)
        siblings = [path for path in by_family[family(target)] + by_family[family(rival)] if path not in (target, rival)
                    and literal(catalog.labels(path, language)[-1]) != literal(caption)]
        rivals = rng.sample(siblings, min(len(siblings), 4))
        filler = []
        while len(rivals) + len(filler) < 6:
            path = rng.choice(all_paths)
            if path not in (target, rival, *rivals, *filler) and literal(catalog.labels(path, language)[-1]) != literal(caption):
                filler.append(path)
        menu = [rival, *rivals, *filler]
        rng.shuffle(menu)
        menu.insert(positions[mode] % 8, target)
        positions[mode] += 1
        expected = target if mode.startswith("explicit") else None
        cases.append({"id": f"department-collision-{split}-{index + 1:04d}", "group": family(target),
                      "contrast_group": family(rival), "expected": expected, "menu": menu, "language": language,
                      "fixture_language": language, "kind": "exact" if expected else "review",
                      "format": "synthetic normalized supplier evidence", "source": "current EZ-base catalog",
                      "evidence": evidence, "scope_evidence": mode,
                      "possible_leaves": [target, rival] if mode == "caption only" else [],
                      "rationale": "Unique literal caption and named catalog scope" if expected else
                                   "A shared caption without a selected or consistent catalog scope"})
    rng.shuffle(cases)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=20)
    checkpoint = verify_checkpoint(config["adapter"])
    fitted = {row["group"] for row in read_json(checkpoint / "training.json")["events"]}
    protected = set(read_json(ROOT / config["protected_families"])["family_ids"])
    if fitted & protected:
        raise ValueError("A protected family was exposed during adapter fitting")
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    named_pools = pools(catalog, config["seed"])
    families = {family(path) for path in catalog.leaves}
    chosen_families, chosen_captions = set(config["exclude_families"]), set()
    reports = {}
    for number, (split, quotas) in enumerate(config["panels"].items()):
        if monotonic() >= stop:
            raise TimeoutError("The collision panels did not finish within the reporting bound")
        seed = config["seed"] + number
        training = split == "training"
        allowed = fitted if training else protected
        unavailable = (families - allowed) | chosen_families
        drafted, occupied = select_cases(catalog, named_pools, quotas, seed, unavailable, chosen_captions)
        cases = authored(catalog, drafted, split, seed)
        if not cases or len(occupied) != len(cases) * 2 or chosen_families & occupied:
            raise ValueError("A collision panel reuses a case or contrast family")
        if not training:
            verify_panel_exposure({case["id"]: case for case in cases}, checkpoint)
        chosen_families.update(occupied)
        descriptor = persist(FOLDER / f"{config['id']}-{split}.jsonl.gz", cases)
        realized = Counter((case["language"], case["scope_evidence"]) for case in cases)
        reports[split] = {"panel": descriptor, "training_eligible": training, "families": len(occupied),
                          "by_language": Counter(case["language"] for case in cases),
                          "scope": Counter(case["scope_evidence"] for case in cases), "target_per_language": quotas,
                          "realized_by_locale_and_scope": {language: {mode: realized[language, mode] for mode in MODE_ORDER}
                                                           for language in LANGUAGES}}
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"catalog": catalog.version, "panels": reports, "seconds": monotonic() - started})
    update_current(phase=f"Froze {sum(item['panel']['records'] for item in reports.values())} catalog collision cases",
                   hill_metrics={name: item["families"] for name, item in reports.items()},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
