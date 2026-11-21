"""Create family-disjoint synthetic EZ-base breadth panels from a pinned catalog."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
import sys

TASK = Path(__file__).resolve().parents[1]
ROOT = TASK.parents[1]
BUNDLE = TASK / "deliverables/agenttrained"
sys.path[:0] = [str(ROOT), str(BUNDLE)]

from framework.datasets.registry import read_jsonl, validate_split_groups
from framework.methodology.state import digest, read_json, write_json
from runtime.catalog import Catalog, terms


VERSION = "1.0.0"
SEED = 2026111923
STEM = "catalog-breadth-v1"
LANGUAGES = ("nl-NL", "en", "fr", "de")
SPLIT_SIZES = {"development": 6, "confirmation": 6, "train": 20}
FORMATS = ("xml", "xlsx", "json", "xml")
GENERIC = re.compile(r"^(?:overig\w*|diverse?|accessoires?|zubehör|toebehoren|others?|miscellaneous)$", re.I)
WORDS = {
    "nl-NL": {"roestvast staal": "RVS", "verzinkt": "met zinklaag", "kunststof": "plastic",
              "aluminium": "alu", "aansluiting": "aansluitpunt", "platverzonken": "vlak verzonken"},
    "en": {"stainless steel": "stainless", "galvanized": "zinc coated", "aluminium": "aluminum",
           "countersunk": "flush head", "external thread": "male thread"},
    "fr": {"acier inoxydable": "inox", "aluminium": "alu", "acier galvanisé": "acier zingué",
           "filetage extérieur": "filetage mâle"},
    "de": {"rostfreier stahl": "edelstahl", "aluminium": "alu", "verzinkt": "mit zinküberzug",
           "außengewinde": "außengewindeanschluss"},
}
COPY = {
    "nl-NL": ("Uitvoering", "Omschrijving van het geleverde artikel", "Vervangingsregel",
              "Het artikel is onbekend. Het genoemde model is alleen compatibel.", "Compatibiliteit"),
    "en": ("Variant", "Description of the item supplied", "Replacement entry",
           "The item supplied is unspecified. The model listed is only a compatibility reference.", "Compatibility"),
    "fr": ("Variante", "Description de l’article livré", "Article de remplacement",
           "L’article livré est indéterminé. Le modèle indiqué sert uniquement de référence de compatibilité.", "Compatibilité"),
    "de": ("Ausführung", "Beschreibung des gelieferten Artikels", "Ersatzartikelposition",
           "Der gelieferte Artikel ist unbekannt. Das genannte Modell ist nur eine Kompatibilitätsangabe.", "Kompatibilität"),
}


def output_paths():
    data = TASK / "datasets"
    return {
        "train": data / "syntheticdata" / f"{STEM}-train.jsonl",
        "development": data / "checkdata/goldensynthetic" / f"{STEM}-development.jsonl",
        "confirmation": data / "checkdata/goldensynthetic" / f"{STEM}-confirmation.jsonl",
    }


def registered_families(paths):
    exclusions = set(paths.values())
    datasets = TASK / "datasets"
    records = [row for base in ("syntheticdata", "checkdata/goldensynthetic", "checkdata/golden")
               for file in (datasets / base).glob("*.jsonl") if file not in exclusions
               for row in read_jsonl(file)]
    native = {file.name: read_json(file) for file in (TASK / "experiments/candidates/native").glob("*.json")}
    for filename, document in native.items():
        if isinstance(annotations := document.get("records"), dict):
            records.extend(annotations.values())
            continue
        # Language annotations reuse existing record locators and contain no new class labels.
        source = native.get(document.get("source_review", ""), {})
        language_annotations = document.get("previously_und")
        if (set(document) != {"basis", "source_review", "reference_run", "previously_und"}
                or not isinstance(language_annotations, dict) or not isinstance(source.get("records"), dict)
                or not language_annotations.keys() <= source["records"].keys()):
            raise ValueError(f"Unrecognized native reference artifact: {filename}")
    return {row["expected"].rsplit("/", 1)[0] for row in records
            if isinstance(row.get("expected"), str) and row["expected"].count("/") == 3}


def eligible_groups(catalog, excluded):
    frequencies = Counter((language, tuple(terms(label))) for path in catalog.leaves
                          for language, label in catalog.nodes[path].items() if language in LANGUAGES)
    groups = defaultdict(lambda: defaultdict(list))
    for path in catalog.leaves:
        branch = path.split("/", 1)[0]
        family = path.rsplit("/", 1)[0]
        if family in excluded:
            continue
        labels = catalog.nodes[path]
        available = tuple(language for language in LANGUAGES if (
            (label := labels.get(language)) and len(label) >= 5 and not GENERIC.fullmatch(label)
            and frequencies[language, tuple(terms(label))] == 1
        ))
        if len(available) >= 2:
            groups[branch][family].append((path, available))
    return groups


def paraphrase(label, language):
    for original, alias in WORDS[language].items():
        label = re.sub(r"\b" + re.escape(original) + r"\b", alias, label, flags=re.IGNORECASE)
    return label


def example(catalog, split, leaf, language, form, negative, number):
    branch = leaf.split("/", 1)[0]
    label = catalog.nodes[leaf][language]
    family = leaf.rsplit("/", 1)[0]
    product_id = f"SYN-BREADTH-V1-{split.upper()}-{number:04}"
    variant, description, unknown, problem, compatibility = COPY[language]
    if negative:
        name = unknown
        desc = problem
        attributes = {compatibility: paraphrase(label, language)}
        expected = None
    else:
        named, separator, qualifier = label.partition(",")
        name = paraphrase(named, language)
        if form == 0 or not separator:
            name = paraphrase(label, language)
            desc = description
            attributes = {}
        else:
            desc = description
            attributes = {variant: paraphrase(qualifier.strip(), language)}
        expected = leaf
    evidence_key = sha256(json.dumps((name, desc, attributes), sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    input_data = {"ProductId": product_id, "Language": language, "name": name, "description": desc,
                  "attributes": attributes}
    return {
        "id": product_id, "group": family, "catalog_family": family, "format": FORMATS[form % len(FORMATS)],
        "language": language, "segment": catalog.nodes[branch]["nl-NL"], "source_profile": "catalog-grounded",
        "expected": expected, "label_status": "synthetic",
        "evidence_case": "compatibility_only" if negative else "catalog_variant",
        "evidence_key": evidence_key, "input": input_data,
        "rationale": ("The product is unidentified and the only named article is a compatibility reference."
                      if negative else "A unique localized catalog name supplies the actual article and variant evidence."),
    }


def produce(catalog, excluded):
    rng = Random(SEED)
    pools = eligible_groups(catalog, excluded)
    splits = {name: [] for name in SPLIT_SIZES}
    seen = set()
    for branch, pool in sorted(pools.items()):
        groups = sorted(pool)
        rng.shuffle(groups)
        # Give each partition one group per branch before assigning further groups.
        assigned = {name: [] for name in SPLIT_SIZES}
        for limit in range(max(SPLIT_SIZES.values())):
            for name, quota in SPLIT_SIZES.items():
                if groups and limit < quota:
                    assigned[name].append(groups.pop())
        for split, families in assigned.items():
            for index, family in enumerate(families):
                leaf, languages = rng.choice(pool[family])
                primary = rng.choice(languages)
                secondary = rng.choice([language for language in languages if language != primary])
                for form, language in enumerate((primary, secondary)):
                    shape = (form + index) % len(FORMATS)
                    if FORMATS[shape] == "xlsx" and language != "nl-NL":
                        shape = 0
                    row = example(catalog, split, leaf, language, shape, form == 1 and index % 3 == 0,
                                  len(splits[split]) + 1)
                    if row["evidence_key"] not in seen:
                        splits[split].append(row)
                        seen.add(row["evidence_key"])
    validate_split_groups(splits, lambda row: (row["group"], row["evidence_key"]))
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    args = parser.parse_args()
    catalog = Catalog(args.catalog)
    paths = output_paths()
    excluded = registered_families(paths)
    splits = produce(catalog, excluded)
    for split, records in splits.items():
        file = paths[split]
        payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records)
        if file.exists() and file.read_text(encoding="utf-8") != payload:
            raise ValueError(f"Refusing to overwrite a published dataset: {file.name}")
        file.write_text(payload, encoding="utf-8")
        eligible = sum(row["expected"] is not None for row in records)
        manifest = {
            "dataset_id": file.stem, "version": VERSION, "split": split, "seed": SEED,
            "records": len(records), "eligible": eligible, "groups": len({row["group"] for row in records}),
            "level1_branches": len({row["segment"] for row in records}),
            "catalog_version": catalog.version, "catalog_sha256": digest(args.catalog), "sha256": digest(file),
            "generator": {"path": Path(__file__).relative_to(ROOT).as_posix(), "sha256": digest(Path(__file__))},
            "external_family_exclusions": len(excluded),
            "origin": "Official catalog descriptions combined with controlled formatting and compatibility-only negatives.",
            "limitations": "Synthetic catalog-derived signals are cleaner than supplier language. The separate authored panel tests natural paraphrases.",
            "breakdown": {field: dict(Counter(row[field] for row in records))
                          for field in ("format", "language", "segment", "evidence_case")},
        }
        write_json(file.with_suffix(".manifest.json"), manifest)
        print(split, len(records), manifest["groups"], manifest["level1_branches"])


if __name__ == "__main__":
    main()
