"""Fit a field-aware numeric-menu ranker on every row of the synthetic archive."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
from time import perf_counter
from unicodedata import normalize

from breadth_datasets import LOCALES, WORDS
from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_context_prior import verify
from teacher_explicit_review import update
from teacher_five_scope import decision
from teacher_wide_numeric import Catalog
from teacher_wide_order_stability import pair


FEATURES = (
    "review", "review_uncertainty", "review_options", "review_no_selected_field",
    "order_exact", "order_overlap", "name_exact", "name_overlap",
    "description_exact", "description_overlap", "properties_exact", "properties_overlap",
    "excluded_exact", "excluded_overlap", "option_exact", "option_overlap",
    "family_context", "section_context", "ordered_identity_differs",
)
TOKEN = re.compile(r"[^\W_]+(?:\*{1,3})?", re.UNICODE)
ORDER = {"supplied item", "ordered variant", "delivered item", "geleverd artikel", "bestelde uitvoering",
         "article fourni", "version commandée", "lieferposition", "bestellte ausführung"}
TITLE = {"name", "article name", "articlename", "product name", "productname", "productnaam",
         "naam", "bezeichnung", "désignation", "article text", "artikelbezeichnung"}
DESCRIPTION = {"description", "omschrijving", "beschreibung", "long text", "specification 1",
               "specificationheader", "lieferantenspezifikation"}
CONTEXT = {words[2].casefold() for words in WORDS.values()} | {"product type", "type de produit", "produktart", "productsoort"}
EXCLUDED = {words[8].casefold() for words in WORDS.values()}
OPTIONS = re.compile(r"(?:variant|alternative|option|variante|uitvoering|ausführung) (?:[ab12])$")
UNCERTAIN = re.compile(r"ordered variant is missing|is unknown|is onbekend|is niet vermeld|ist unbekannt|"
                       r"est inconnue|is unspecified|variante indéterminée")


def tokens(value):
    return tuple(TOKEN.findall(normalize("NFKC", value).casefold()))


def phase_text(values):
    words = tuple(word for value in values for word in tokens(value))
    return " " + " ".join(words) + " ", frozenset(words)


class Evidence:
    def __init__(self, text):
        areas = {name: [] for name in ("order", "title", "description", "other", "excluded", "options", "context")}
        for chunk in text.split(" | "):
            field, delimiter, value = chunk.partition(": ")
            name = field.strip().casefold()
            if not delimiter:
                areas["description"].append(chunk)
            elif name in ORDER:
                areas["order"].append(value)
            elif name in TITLE:
                areas["title"].append(value)
            elif name in DESCRIPTION:
                areas["description"].append(value)
                nested, separator, detail = value.partition(": ")
                if separator and nested.casefold() in ORDER:
                    areas["order"].append(detail)
            elif name in EXCLUDED:
                areas["excluded"].append(value)
            elif OPTIONS.fullmatch(name):
                areas["options"].append(value)
            elif name in CONTEXT:
                areas["context"].append(value)
            elif name not in {"brand", "merk", "marque", "marke"}:
                areas["other"].append(value)
        self.roles = [phase_text(areas[name]) for name in ("order", "title", "description", "other", "excluded", "options")]
        self.context = phase_text(areas["context"])[0]
        self.explicit = bool(areas["order"])
        self.uncertainty = bool(UNCERTAIN.search(text.casefold()))
        self.options = min(1., len(areas["options"]) / 2)

    def features(self, label):
        if label is None:
            return [1., self.uncertainty, self.options, not self.explicit, *([0.] * (len(FEATURES)-4))]
        phrase, words, family, section = label
        matches = []
        for text, present in self.roles:
            matches.extend((phrase in text, len(words & present) / len(words)))
        return [0., 0., 0., 0., *matches, family in self.context, section in self.context,
                self.explicit and matches[1] < .35]


def catalog_labels(catalog):
    index = {}
    for path in sorted(catalog.leaves):
        for locale in LOCALES:
            _, section, family, name = catalog.labels(path, locale)
            phrase, words = phase_text([name])
            if words:
                index[locale, path] = phrase, words, phase_text([family])[0], phase_text([section])[0]
    return index


def rivals(labels, eligible):
    pools, families, phrases = defaultdict(list), defaultdict(list), defaultdict(list)
    for (locale, path), item in labels.items():
        if path not in eligible:
            continue
        family = path.rsplit("/",1)[0]
        lead = min(item[1], key=lambda token: (-len(token), token))
        pools[locale, lead].append(path)
        families[locale, family].append(path)
        phrases[locale, item[0]].append(path)
    choices = {}
    universe = sorted(eligible)
    for (locale, path), item in labels.items():
        if path not in eligible:
            continue
        family = path.rsplit("/",1)[0]
        lead = min(item[1], key=lambda token: (-len(token), token))
        same = [other for other in families[locale, family] if other != path]
        external = [other for other in phrases[locale, item[0]] + pools[locale, lead]
                    if other.rsplit("/",1)[0] != family]
        # Keep a small deterministic held-in reserve for singleton and rare names.
        choices[locale, path] = same[:10], list(dict.fromkeys(external[:20] + universe[:20]))
    return choices


def example(row, labels, references, number):
    locale = row["language"]
    anchor = row["source_leaf"]
    same, external = references[locale, anchor]
    paths = [row["expected"]] if row["expected"] else list(row["possible_leaves"])
    for pool in (same, external, external):
        if len(paths) == 3:
            break
        available = [path for path in pool if path not in paths and (locale, path) in labels]
        if available:
            paths.append(available[number % len(available)])
    if len(paths) != 3:
        raise ValueError("A field ranker example needs two distinct distractors")
    evidence = Evidence(row["evidence"])
    return [evidence.features(labels[locale, path]) for path in paths] + [evidence.features(None)]


def fit(config, catalog):
    import numpy as np

    begun = perf_counter()
    manifest = read_json(ROOT / config["manifest"])
    audit = read_json(ROOT / config["audit"])
    if not audit["verified"] or audit["counts"]["records"] != manifest["records"]:
        raise ValueError("Expected the fully audited curriculum")
    labels = catalog_labels(catalog)
    references = rivals(labels, set(manifest["exact_leaves"]))
    weights = np.zeros(len(FEATURES), dtype=np.float64)
    checkpoints = {}
    read, right, updates = 0, 0, 0
    selected = Counter()
    random = np.random.default_rng(config["seed"])
    batch_size = config["batch_size"]
    for ordinal, shard in enumerate(manifest["shards"], 1):
        path = ROOT / shard["path"]
        if digest(path) != shard["sha256"]:
            raise ValueError("The training archive changed")
        matrix = np.empty((shard["records"], 4, len(FEATURES)), dtype=np.float32)
        targets = np.empty(shard["records"], dtype=np.int8)
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for index, line in enumerate(stream):
                row = json.loads(line)
                matrix[index] = example(row, labels, references, read)
                targets[index] = 0 if row["expected"] else 3
                selected["exact" if row["expected"] else "review"] += 1
                read += 1
        if index + 1 != shard["records"]:
            raise ValueError("Training shard was truncated")
        order = random.permutation(shard["records"])
        for first in range(0, len(matrix), batch_size):
            positions = order[first:first+batch_size]
            batch, outcomes = matrix[positions], targets[positions]
            scores = batch @ weights
            right += int((scores.argmax(axis=1) == outcomes).sum())
            scores -= scores.max(axis=1, keepdims=True)
            probability = np.exp(scores)
            probability /= probability.sum(axis=1, keepdims=True)
            probability[np.arange(len(outcomes)), outcomes] -= 1.
            gradient = np.einsum("ij,ijk->k", probability, batch) / len(batch)
            weights -= config["learning_rate"] * (gradient + config["regularization"] * weights)
            updates += 1
        if read in config.get("checkpoint_records", []):
            checkpoints[str(read)] = weights.tolist()
        if ordinal % 5 == 0:
            print(f"Ranker fit: {read:,} rows in {perf_counter()-begun:.1f} seconds", flush=True)
    if read != manifest["records"]:
        raise ValueError("The field ranker did not fit on every audited record")
    write_json(ROOT / config["output"], {
        "features": FEATURES, "weights": weights.tolist(), "examples": read, "updates": updates,
        "training_targets": selected, "catalog": catalog.version, "online_four_choices_exact": right,
        "dataset_manifest_sha256": digest(ROOT / config["manifest"]), "checkpoints": checkpoints,
        "seconds": perf_counter()-begun,
    })


def measure(config, catalog):
    import numpy as np

    begun = perf_counter()
    model = read_json(ROOT / config["ranker"])
    if model["features"] != list(FEATURES) or model["catalog"] != catalog.version:
        raise ValueError("Incompatible fitted field ranker")
    weights = np.asarray(model["weights"])
    checkpoint_weights = {name:np.asarray(values) for name, values in model.get("checkpoints", {}).items()}
    labels = catalog_labels(catalog)
    output = {}
    methods = ["reference", *config["settings"]]
    for name, entry in config["cohorts"].items():
        source = read_json(ROOT / entry["source"])
        scores = read_json(ROOT / entry["scores"])
        if scores["catalog"] != catalog.version or scores["adapters"]["reference"] != config["reference"]:
            raise ValueError("Reference score fingerprints differ")
        key = entry["panel"]
        rows = pair(*(scores["panels"][key + mode]["cases"] for mode in ("", "-alternate")),
                    entry.get("arm", "reference"), .5)
        metrics = {method:Counter(eligible=0,exact=0,wrong=0,abstained=0,controls=0,reviewed=0)
                   for method in methods}
        changes = defaultdict(list)
        for article, row in zip(source, rows, strict=True):
            if any(article[field] != row[field] for field in ("id", "paths", "expected")):
                raise ValueError("Incompatible held-out score panel")
            language = catalog.language(article["language"])
            features = Evidence(article["evidence"])
            matrix = np.asarray([features.features(None),
                                 *(features.features(labels[language,path]) for path in article["paths"])])
            values = matrix @ weights
            before = decision(row)
            base = np.asarray(row["scores"]["combined"])
            expected = row["expected"]
            for method in methods:
                after = before
                if method.startswith("ranker"):
                    snapshot = method.removeprefix("ranker:")
                    logits = values if method == "ranker" else matrix @ checkpoint_weights[snapshot]
                    after = decision({**row,"scores":{"combined":logits}})
                elif method != "reference":
                    weight = float(method.removeprefix("issued:"))
                    # Center the field scores at the ranker's review score and
                    # leave the model's existing review decisions in place.
                    correction = weight * np.clip(values-values[0], -4., 4.)
                    adjusted = decision({**row,"scores":{"combined":base+correction}})
                    after = adjusted if before and adjusted else before
                update(metrics[method], expected, after)
                if before != after:
                    changes[method].append({"id":row["id"],"expected":expected,"before":before,"after":after})
        output[name] = {"metrics":metrics,"changes":changes,"cases":len(source)}
    write_json(ROOT / config["output"], {"cohorts":output,"paired_cases":sum(item["cases"] for item in output.values()),
                                         "seconds":perf_counter()-begun})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    verify(config)
    catalog = Catalog(ROOT / config["catalog"])
    if config["mode"] == "fit":
        fit(config, catalog)
    elif config["mode"] == "replay":
        measure(config, catalog)
    else:
        raise ValueError("Expected fit or replay")


if __name__ == "__main__":
    main()
