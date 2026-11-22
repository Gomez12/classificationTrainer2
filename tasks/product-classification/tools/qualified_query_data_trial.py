"""Audit and normalize authored scope distinctions for query-model training."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from archive_trial import reader
from catalog_article_role_data import excluded_families
from catalog_breadth_data import Catalog
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from golden_inputs import supplier_products
from long_trial import TASK, page
from native_review import registered_native_annotations
from role_retrieval import words


FORMATS = {"nl-NL": ("zip", "xlsx"), "fr": ("xml", "xml"), "en": ("xml", "json"), "de": ("json", "xlsx")}
UNCERTAIN = {
    "nl-NL": "De leverancier noemt het type alleen in de assortimentskop. De exacte uitvoering van deze bestelregel is nog niet vastgelegd.",
    "en": "The order page gives a shared product title. The article version to be supplied remains unspecified.",
    "fr": "Le titre est commun à la gamme. La variante qui sera effectivement livrée reste à confirmer.",
    "de": "Die Sortimentsüberschrift gilt für mehrere Modelle. Die gelieferte Ausführung bleibt offen.",
}
CONTEXT_FIELDS = {"nl-NL": "Apart leverbaar", "en": "Comparison article", "fr": "Référence séparée", "de": "Vergleichsartikel"}


def make_row(index, catalog, group, paths, leaf, locale, query, description, context):
    identity = f"SYN-SCOPED-QUERY-V1-{index:04}"
    name = catalog.nodes[leaf or paths[0]][locale]
    families = [path.rsplit("/", 1)[0] for path in paths]
    mode = FORMATS[locale][index % 2]
    properties = {CONTEXT_FIELDS[locale]: context} if context else {}
    product = {"ProductId": identity, "Language": locale, "name": name, "description": description,
               "attributes": properties}
    fingerprint = sha256(json.dumps((name, description, properties), ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return {"id": identity, "group": group, "catalog_family": leaf.rsplit("/", 1)[0] if leaf else families[0],
            "catalog_families": families, "format": mode, "language": locale,
            "segment": catalog.nodes[paths[0].split("/", 1)[0]]["nl-NL"],
            "source_profile": "teacher-authored-catalog-scope", "label_status": "synthetic",
            "expected": leaf, "query_target": query, "evidence_key": fingerprint,
            "input": product, "evidence_case": "explicit_scope" if leaf else "shared_title_without_scope",
            "rationale": "The source describes a distinguishing role or configuration explicitly." if leaf else
                         "The product title maps to multiple official catalog paths and the required distinction is absent."}


def curated(catalog, authored, protected_labels, excluded):
    index = defaultdict(list)
    for leaf in catalog.leaves:
        index[leaf.rsplit("/", 1)[1]].append(leaf)
    variants = defaultdict(list)
    with authored.open(encoding="utf-8", newline="") as file:
        for group, code, locale, query, story in csv.reader(file, delimiter="\t"):
            options = index[code]
            if len(options) != 1 or locale not in FORMATS or not story or not 1 <= len(query.split()) <= 12:
                raise ValueError("The authored target or article evidence cannot be validated")
            leaf, = options
            if not catalog.nodes[leaf].get(locale) or not catalog.nodes[leaf].get("en"):
                raise ValueError("The authored case requires a local and English catalog label")
            if any(tuple(words(text)) in protected_labels for text in catalog.nodes[leaf].values()):
                raise ValueError("Same catalog wording as an existing held-out target")
            variants[identifier("scope-" + group)].append((leaf, locale, query, story))
    produced = []
    used = set(excluded)
    for group, entries in variants.items():
        paths = [entry[0] for entry in entries]
        families = {path.rsplit("/", 1)[0] for path in paths}
        names = {catalog.nodes[path]["en"].casefold() for path in paths}
        if len(names) != 1 or len(families) != len(paths) or len(paths) < 2 or families & used:
            raise ValueError("A named ambiguity does not contain disjoint same-name catalog roles")
        used.update(families)
        for path, locale, query, story in entries:
            other = next(candidate for candidate in paths if candidate != path)
            context = " > ".join(value for value in catalog.labels(other, locale)[1:3] if value)
            produced.append(make_row(len(produced) + 1, catalog, group, paths, path, locale, query, story, context))
        locale = entries[-1][1]
        produced.append(make_row(len(produced) + 1, catalog, group, paths, None, locale, "UNKNOWN", UNCERTAIN[locale], None))
    return produced


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    archive = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    controls = spec["scope_corpus"]
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running",
              "started_at": now(), "metrics": {}, "device": "cpu"}

    def publish(phase):
        result.update(phase=phase, updated_at=now())
        write_json(folder / f"result-{number:02}.json", result)
        page(report, archive, result)

    publish("Verifying authored catalog scopes and current evaluation exclusions")
    source = (TASK / controls["authored"]["path"]).resolve()
    parent = TASK / "datasets/syntheticdata" / (identifier(controls["parent"]["id"]) + ".jsonl")
    if (not source.is_relative_to(TASK / "experiments/candidates")
            or digest(source) != controls["authored"]["sha256"] or digest(parent) != controls["parent"]["sha256"]
            or read_json(parent.with_suffix(".manifest.json"))["split"] != "train"):
        raise ValueError("The selected synthetic source artifacts changed")
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]:
        raise ValueError("The sealed catalog/parser changed")
    catalog = Catalog(bundle / manifest["catalog"]["path"])
    protected = [row for path in (TASK / "datasets/checkdata").rglob("*.jsonl") for row in read_jsonl(path)]
    protected.extend(registered_native_annotations(TASK))
    labels = {tuple(words(value)) for row in protected if (leaf := row.get("expected")) in catalog.nodes
              for value in catalog.nodes[leaf].values()}
    excluded = excluded_families()
    examples = curated(catalog, source, labels, excluded)
    if not examples:
        raise ValueError("The authored corpus is empty")
    parse = reader(bundle, "qualified_query_data_runtime")
    with TemporaryDirectory(dir=folder) as temp:
        parsed = supplier_products(examples, Path(temp), parse)
        for row in examples:
            if monotonic() >= args.deadline - 15:
                raise TimeoutError("The corpus could not be completely verified")
            product = parsed[row["id"]]
            if product.reason or product.product_id != row["id"] or not product.evidence:
                raise ValueError("The sealed article reader lost authored evidence")
            row["model_evidence"] = product.evidence
    inherited = {row["evidence_key"]: row for row in read_jsonl(parent)}
    rows = [*inherited.values(), *examples]
    if len({row["evidence_key"] for row in rows}) != len(rows):
        raise ValueError("A scoped training example repeats existing product evidence")
    normalized = folder / (identifier(controls["id"]) + ".jsonl")
    with normalized.open("x", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    inventory = {"id": normalized.stem, "version": "1.0.0", "split": "train", "records": len(rows),
                 "path": normalized.relative_to(ROOT).as_posix(), "sha256": digest(normalized),
                 "catalog_version": catalog.version, "catalog_sha256": manifest["catalog"]["sha256"],
                 "groups": len({row["group"] for row in rows}), "added_cases": len(examples),
                 "added_groups": len({row["group"] for row in examples}),
                 "added_families": len({row["catalog_family"] for row in examples if row["expected"]}),
                 "collision_controls": sum(row["expected"] is None for row in examples),
                 "languages": dict(Counter(row["language"] for row in examples)),
                 "formats": dict(Counter(row["format"] for row in examples)),
                 "parent": controls["parent"], "authored": controls["authored"]}
    write_json(normalized.with_suffix(".manifest.json"), inventory)
    result.update(status="measured", finished_at=now(), curriculum=inventory)
    publish("Saved verified scope distinctions for the retrieval curriculum")


if __name__ == "__main__":
    main()
