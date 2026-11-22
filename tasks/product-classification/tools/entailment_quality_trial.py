"""Screen candidate support pairs for ambiguous catalog relationships."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from time import monotonic

from catalog_qualifier_guard import dimension_values, incompatible
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from long_trial import TASK, page
from catalog_breadth_data import Catalog
from product_names import named_fields


GENERIC_ROLE = re.compile(r"\b(?:toebehoren|onderdelen|accessoires?|pièces détachées|zubehör|ersatzteile|spare parts?)\b", re.I)
GENERAL = re.compile(r"^(?:overige?|other|divers|diverse|miscellaneous|sonstige|autres?)(?:\W|$)", re.I)
ATTRIBUTES = {"uitvoering", "variant", "variante", "ausführung", "materiaal", "material", "matière",
              "finish", "afwerking", "traitement de surface", "werkstoff", "norm", "standard"}
DIMENSIONS = ("material", "finish", "power", "thread")
STANDARD = re.compile(r"\b(?:EN[ -]+ISO|ISO|DIN|EN)[ -]+\d+(?:[-.]\d+)*\b", re.I)


def selected_fields(evidence):
    names, descriptions = named_fields(evidence)
    traits = [part.partition(": ")[2] for part in evidence.split(" | ")
              if part.partition(": ")[0].casefold() in ATTRIBUTES]
    return " ".join((*sorted(names), *sorted(descriptions), *traits)).casefold()


def labels_for(catalog, leaf, language):
    tag = catalog.language(language)
    return [catalog.nodes[leaf][tag], catalog.nodes[leaf]["nl-NL"]]


def catalog_conflict(catalog, expected, alternative, primary, language):
    true_labels = labels_for(catalog, expected, language)
    alt_labels = labels_for(catalog, alternative, language)
    for dimension in DIMENSIONS:
        required = set().union(*(dimension_values(dimension, phrase.casefold()) for phrase in true_labels))
        other = set().union(*(dimension_values(dimension, phrase.casefold()) for phrase in alt_labels))
        present = dimension_values(dimension, primary)
        if len(required) != 1 or len(other) != 1 or required != present:
            continue
        if incompatible(dimension, next(iter(required)), next(iter(other))):
            return dimension
    def standards(text):
        return {re.sub(r"\s+", "", fragment).casefold() for fragment in STANDARD.findall(text)}
    a = standards(" ".join(true_labels))
    b = standards(" ".join(alt_labels))
    if len(a) == len(b) == 1 and a.isdisjoint(b) and standards(primary) == a:
        return "standard"
    return None


def disposition(row, catalog, primary):
    leaf = row["candidate"]
    expected = row["expected"]
    labels = labels_for(catalog, leaf, row["language"])
    if any(GENERAL.search(label) for label in labels):
        return "generic_leaf", False
    if row["supported"]:
        return "supported", True
    if row["contrast"] == "sibling":
        proof = catalog_conflict(catalog, expected, leaf, primary, row["language"])
        return f"sibling_{proof}" if proof else "ambiguous_sibling", bool(proof)
    if not expected:
        return "insufficient", True
    return "other_role", True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    number = spec["round"]
    archive = read_json(folder / "progress.json")
    source = archive["rounds"][spec["curriculum_round"] - 1]
    original = source["curriculum"]
    path = (ROOT / original["path"]).resolve()
    if (not source.get("teacher_review") or not path.is_relative_to(folder.resolve())
            or digest(path) != original["sha256"]):
        raise ValueError("The reviewed source curriculum changed")
    catalog_file = TASK / "references/catalogs" / f"{identifier(spec['catalog_version'])}.json.gz"
    if digest(catalog_file) != original["catalog_sha256"]:
        raise ValueError("The official catalog changed")
    catalog = Catalog(catalog_file)
    articles = defaultdict(list)
    for row in read_jsonl(path):
        articles[row["evidence_key"]].append(row)
    kept, counts, omitted = [], Counter(), Counter()
    for rows in articles.values():
        if monotonic() >= args.deadline - 12:
            raise TimeoutError("The curriculum screen did not finish")
        product = rows[0]
        expected = product["expected"]
        primary = selected_fields(product["model_evidence"])
        # Templates can copy a full host noun while using a generic accessory as the target.
        if expected and product["source_profile"] == "dirtyinput-aggregate-formats" and any(
            GENERIC_ROLE.search(label) for label in labels_for(catalog, expected, product["language"])
        ):
            omitted["generic_accessory_target"] += len(rows)
            continue
        selected = []
        for row in rows:
            reason, keep = disposition(row, catalog, primary)
            if keep:
                selected.append((row, reason))
            else:
                omitted[reason] += 1
        if expected and not any(row["supported"] for row, _ in selected):
            omitted["no_supported_target"] += len(selected)
            continue
        for row, reason in selected:
            kept.append(row)
            counts[reason] += 1
    output = folder / f"{identifier(spec['dataset_id'])}.jsonl"
    with output.open("x", encoding="utf-8") as stream:
        for row in kept:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    inventory = {
        **original, "id": output.stem, "sha256": digest(output), "path": output.relative_to(ROOT).as_posix(),
        "pairs": len(kept), "groups": len({row["group"] for row in kept}),
        "families": len({row["expected"].rsplit("/", 1)[0] for row in kept if row["expected"]}),
        "records": len({row["evidence_key"] for row in kept}), "audit": dict(counts), "omitted": dict(omitted),
        "source_profiles": dict(Counter(row["source_profile"] for row in kept)),
        "parent_sha256": original["sha256"], "filter_sha256": digest(Path(__file__)),
    }
    write_json(output.with_suffix(".manifest.json"), inventory)
    result = {"round": number, "hypothesis": spec["hypothesis"], "metrics": {}, "status": "measured",
              "device": "cpu", "curriculum": inventory, "updated_at": now(),
              "phase": "Saved audited synthetic candidate-support labels"}
    write_json(folder / f"result-{number:02}.json", result)
    page(TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html", archive, result)


if __name__ == "__main__":
    main()
