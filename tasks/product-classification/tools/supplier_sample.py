"""Construct and register a catalog-grounded synthetic sample of supplier export shapes."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
import sys
from time import perf_counter

from defusedxml.ElementTree import iterparse

TASK = Path(__file__).resolve().parents[1]
ROOT = TASK.parents[1]
BUNDLE = TASK / "deliverables/agenttrained"
sys.path[:0] = [str(ROOT), str(BUNDLE)]

from dirty_adapters import local_name
from framework.datasets.registry import read_jsonl, validate_split_groups
from framework.methodology.state import digest, read_json, write_json
from runtime.archives import spreadsheet
from runtime.catalog import Catalog, terms


SEED = 2026111810
DATASET = "supplier-sample-v3"
OUTPUT = TASK / "datasets/checkdata/goldensynthetic"
COLORS = ("antraciet", "grafiet", "marine", "zwart", "lichtgrijs", "steengrijs", "kobaltblauw", "zand", "olijf", "roest", "donkergroen")
REPHRASE = {
    "werkbroek": "servicebroek", "poloshirt": "werkpolo", "overhemd": "werkhemd",
    "sweater": "werktrui", "amerikaans overall": "tuinbroekmodel", "amerikaanse overall": "werkpak met bretels",
    "bodywarmer": "mouwloos werkvest", "werkjas": "werkjack", "t-shirt": "werkshirt met korte mouwen",
    "veiligheidsschoen": "werkschoen met beschermneus", "veiligheidslaars": "beschermlaars",
    "korte broek": "werkshort", "broekriem": "riem voor werkbroeken",
    "polyester": "PES polyester", "elastaan": "stretchvezel elastaan",
}
FIBERS = set("katoen polyester polyamide elastaan lyocell nylon cordura acryl wol viscose modacryl pvc siopor elastomeer flexothane leder leer kevlar".split())
GRADE = re.compile(r"^(.*?)(?:[, ]+)(SB|S[1-7](?:P[LS]?|[LS])?)$", re.IGNORECASE)
FAMILY_CONTEXT = {
    "7819/7830/7831": "Signaaluitvoering met reflecterende stroken voor hoge zichtbaarheid volgens EN ISO 20471.",
    "7819/7830/7893": "Vlamvertragende uitvoering voor werkzaamheden met thermische blootstelling.",
    "7819/7830/46698": "Cleanroom-uitvoering voor gecontroleerde deeltjesarme ruimtes.",
    "7819/7830/46699": "Cleanroom-uitvoering voor gecontroleerde deeltjesarme ruimtes.",
    "7819/7830/8190": "Gewone werkbroek zonder gecertificeerde zichtbaarheid, vlamvertraging of cleanroom-uitvoering.",
    "7819/7830/8297": "Gewoon werkshirt zonder gecertificeerde zichtbaarheid, vlamvertraging of cleanroom-uitvoering.",
    "7819/7830/8292": "Gewone werkpolo zonder gecertificeerde zichtbaarheid of vlamvertraging.",
    "7819/7830/8264": "Gewone werktrui zonder gecertificeerde zichtbaarheid of vlamvertraging.",
    "7819/7830/8228": "Gewone werkoverall zonder gecertificeerde zichtbaarheid of vlamvertraging.",
    "7819/7830/8083": "Gewone werkjas zonder gecertificeerde zichtbaarheid of vlamvertraging.",
}


def hierarchy_index(catalog):
    by_leaf = {leaf.rsplit("/", 1)[1]: leaf for leaf in catalog.leaves}
    by_labels = defaultdict(set)
    for leaf in catalog.leaves:
        for language in catalog.languages:
            labels = catalog.labels(leaf, language)
            if all(labels):
                by_labels[tuple(value.casefold().strip() for value in labels)].add(leaf)
    return by_leaf, {key: values.pop() for key, values in by_labels.items() if len(values) == 1}


def profile_xml(path, leaf_ids):
    stack = []
    groups, annotations, fields = Counter(), Counter(), Counter()
    current = None
    language = "und"
    with path.open("rb") as stream:
        for event, node in iterparse(stream, events=("start", "end"), forbid_dtd=True):
            name = local_name(node)
            if event == "start":
                stack.append((name, node))
                if len(stack) > 96:
                    raise ValueError("XML nesting exceeds the supplier parser depth")
                if len(stack) == 1:
                    if name != "Webshop":
                        raise ValueError(f"Expected an EZ-base WebshopXML export: {path.name}")
                    language = node.get("language") or language
                if name == "ArticleGroup" and len(stack) == 3 and stack[-2][0] == "ArticleGroups":
                    current = {"n": 0, "leaf_ids": set()}
                continue
            if current is not None:
                parent = stack[-2][0]
                if name == "SupplierHeader" and parent == "SupplierHeaders":
                    fields[node.get("name", "").casefold()] += 1
                if name == "Article" and parent == "Articles":
                    current["n"] += 1
                if name == "Classification" and parent == "Classifications":
                    value = node.get("id")
                    if value in leaf_ids:
                        current["leaf_ids"].add(leaf_ids[value])
                if name == "ArticleGroup" and len(stack) == 3:
                    labels = current["leaf_ids"]
                    key = next(iter(labels)) if len(labels) == 1 else "unmapped"
                    groups[key] += 1
                    annotations[key] += current["n"]
                    current = None
            stack.pop()
            if stack:
                stack[-1][1].remove(node)
            node.clear()
    return language, groups, annotations, fields


def profile_xlsx(path, labels):
    groups, annotations, fields = defaultdict(set), Counter(), Counter()
    with closing(spreadsheet(path.read_bytes())) as sheets:
        for sheet, rows in sheets:
            headers = next(rows, ())
            if not ({"SupplierArticleNumber", "ArticleID"} & set(headers)):
                raise ValueError(f"Expected an EZ-base XLSX export: {path.name}")
            properties = [label for label in headers if label and re.fullmatch(r"Header\d+", label)]
            for index, values in enumerate(rows, 2):
                if not any(value not in ("", None) for value in values):
                    continue
                record = dict(zip(headers, values))
                label_key = tuple(str(record.get(f"ClassificationLevel{n}") or "").strip().casefold()
                                  for n in range(1, 5))
                leaf = labels.get(label_key, "unmapped")
                groups[leaf].add(record.get("ArticleGroupID") or (sheet, index))
                annotations[leaf] += 1
                for field in properties:
                    if value := record.get(field):
                        fields[str(value).casefold()] += 1
    return "nl-NL", Counter({leaf: len(group) for leaf, group in groups.items()}), annotations, fields


def profile(input_path, catalog):
    by_leaf, by_labels = hierarchy_index(catalog)
    result = {}
    for path in sorted(input_path.iterdir()):
        if path.name.startswith(".") or not path.is_file():
            continue
        started = perf_counter()
        kind = path.suffix.lower().lstrip(".")
        if kind == "xml":
            language, groups, annotations, fields = profile_xml(path, by_leaf)
        elif kind == "xlsx":
            language, groups, annotations, fields = profile_xlsx(path, by_labels)
        else:
            raise ValueError(f"Unsupported supplier profile source: {path.name}")
        result[path.name] = {
            "format": kind, "language": language, "sha256": digest(path),
            "articles": sum(annotations.values()), "class_group_links": sum(groups.values()),
            "unmapped_articles": annotations.get("unmapped", 0),
            "annotation_article_counts": dict(sorted(annotations.items())),
            "annotation_group_counts": dict(sorted(groups.items())),
            "profile_seconds": round(perf_counter() - started, 3),
            "attribute_counts": dict(fields.most_common(30)),
        }
    return result


def apportion(weights, total):
    denominator = sum(weights.values())
    quotas = {key: Fraction(weight, denominator) * total for key, weight in weights.items()}
    result = {key: int(quota) for key, quota in quotas.items()}
    order = sorted(quotas, key=lambda key: (-(quotas[key] - result[key]), key))
    for key in order[:total - sum(result.values())]:
        result[key] += 1
    return result


def proportions(sources, catalog):
    """Keep source and category totals proportional while widening within each family."""
    counts = {source: info["articles"] for source, info in sources.items()}
    allocation = apportion(counts, (sum(counts.values()) + 5) // 10)
    family_leaves = defaultdict(list)
    for leaf in catalog.leaves:
        family_leaves[leaf.rsplit("/", 1)[0]].append(leaf)
    result = {}
    for name, info in sources.items():
        by_family = defaultdict(Counter)
        for leaf, count in info["annotation_article_counts"].items():
            family = leaf.rsplit("/", 1)[0]
            by_family[family][leaf] += count
        order = apportion({family: sum(counts.values()) for family, counts in by_family.items()}, allocation[name])
        samples = Counter()
        for family, number in order.items():
            exploration = max(number // 3, int(number >= 2 and allocation[name] < 10))
            observed = apportion(by_family[family], number - exploration)
            samples.update(observed)
            if family != "unmapped":
                siblings = sorted(family_leaves[family], key=lambda leaf: (leaf in by_family[family], leaf))
                rng = Random(f"{SEED}/{name}/{family}")
                # Draw different siblings before repeating an individual catalog leaf.
                candidates = [leaf for leaf in siblings if leaf not in by_family[family]] or siblings
                rng.shuffle(candidates)
                for n in range(exploration):
                    samples[candidates[n % len(candidates)]] += 1
            else:
                samples["unmapped"] += exploration
        if sum(samples.values()) != allocation[name]:
            raise ValueError(f"Sample quota mismatch for {name}")
        result[name] = +samples
    return result


def group_labels(catalog, planned, previous):
    """Keep known equivalent descriptions together across formats, languages and splits."""
    parents = {}

    def root(key):
        parents.setdefault(key, key)
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    def merge(first, second):
        parent, child = sorted((root(first), root(second)))
        parents[child] = parent

    names = {}
    for leaf in sorted(planned | previous - {"unmapped"}):
        if leaf not in catalog.nodes:
            continue
        root(leaf)
        for description in catalog.nodes[leaf].values():
            key = " ".join(terms(description))
            if key:
                merge(names.setdefault(key, leaf), leaf)
    return {leaf: root(leaf) for leaf in planned | previous}


def split_groups(leaf_groups, counts, previous):
    weights = Counter()
    in_development = {leaf_groups[key] for key in previous}
    for leaves in counts.values():
        for leaf, amount in leaves.items():
            weights[leaf_groups[leaf]] += amount
    target = (sum(weights.values()) * 35 + 50) // 100
    eligible = [group for group in weights if group not in in_development and group != "unmapped"]
    eligible.sort(key=lambda group: sha256(f"{SEED}/{group}".encode()).digest())
    confirmation = set()
    remaining = target
    for group in eligible:
        if weights[group] <= remaining:
            confirmation.add(group)
            remaining -= weights[group]
    return confirmation


def rewrite(text):
    expression = r"\b(?:" + "|".join(re.escape(key) for key in sorted(REPHRASE, key=len, reverse=True)) + r")\b"
    return re.sub(expression, lambda token: REPHRASE[token.group().casefold()], text, flags=re.IGNORECASE)


def sample_evidence(catalog, leaf, source, rng, style):
    if source.endswith(".xlsx"):
        attributes = {"kleur": rng.choice(COLORS), "lengtemaat": str(rng.randrange(28, 37, 2)),
                      "breedtemaat": str(rng.randrange(28, 53, 2)), "pasvorm": rng.choice(("recht", "ruim", "getailleerd"))}
    elif source == "wd40.xml":
        attributes = {"Inhoud": f"{rng.choice((150, 200, 250, 300, 400, 500))} ml",
                      "verpakt per": str(rng.choice((1, 6, 8, 12, 16, 24))), "kleur": rng.choice(COLORS)}
    else:
        attributes = {"Kleur": rng.choice(COLORS), "EU-maat": str(rng.randrange(34, 67)),
                      "Collectie": f"Testlijn {rng.randrange(11,50)}", "doekgewicht": f"{rng.randrange(170,411,5)} g/m²"}
    if style == "insufficient":
        name = rng.choice(("Uitvoering voor werkplaats", "Artikel uit serviceassortiment", "Ontbrekende productspecificatie",
                           "Voorraadartikel", "Artikelkaart zonder type", "Leverbare variant"))
        description = rng.choice(("Alleen de uitvoering en verpakkingsgegevens zijn ingevuld.",
                                  "Functionele omschrijving ontbreekt in deze export.",
                                  "De artikelkaart vermeldt alleen maat of uitvoering.",
                                  "Artikeltype volgt in een aanvullende specificatie."))
        return name, description, attributes, None

    label = catalog.nodes[leaf]["nl-NL"]
    family = leaf.rsplit("/", 1)[0]
    parent = catalog.nodes[family]["nl-NL"]
    grade = GRADE.fullmatch(label)
    noun, separator, qualifier = label.partition(", ")
    if grade and any(word in noun.casefold() for word in ("schoen", "laars")):
        noun = grade[1].rstrip(",")
        attributes["Veiligheidsklasse"] = grade[2]
        attributes.pop("doekgewicht", None)
    if separator and set(terms(qualifier)) and set(terms(qualifier)) <= FIBERS:
        attributes["stofsamenstelling"] = qualifier
    elif separator:
        attributes["uitvoering"] = qualifier
    name = label if style == "catalog-wording" else rewrite(noun)
    qualification = " ".join(value for key, value in attributes.items()
                             if key in {"Veiligheidsklasse", "stofsamenstelling", "uitvoering"})
    if style == "structured":
        description = rng.choice(("Artikel voor de professionele werkplaats.", "Serie voor dagelijks gebruik.",
                                  "Standaard artikel met uitvoeringsgegevens in de velden."))
    elif style == "catalog-wording":
        description = rng.choice(("Bestelbare uitvoering voor zakelijk gebruik.", "Productspecificatie voor dit artikel.",
                                  "Leveranciersartikel voor de werkvoorraad."))
    else:
        description = f"{rewrite(noun)}. {qualification}.".strip(". ") + "."
        if rng.randrange(3) == 0:
            name = rng.choice(("Werkuitvoering", "Magazijnartikel", "Uitvoering voor de werkplaats"))
    # Different catalog paths can share a label. Include product-use evidence for applicable families.
    if family in FAMILY_CONTEXT:
        description += " " + FAMILY_CONTEXT[family]
    elif family.startswith("7819/7830/") and any(term in parent.casefold() for term in ("werk", "broek", "shirt", "jas", "trui")):
        description += " Gewone bedrijfskleding voor dagelijks werk."
    elif family.startswith("7819/8370/") and any(term in parent.casefold() for term in ("hoog", "laag", "laarz")):
        shape = "Hoge schacht" if "hoog" in parent.casefold() else "Lage schacht" if "laag" in parent.casefold() else "Instaplaars"
        description += f" {shape}."
    if rng.randrange(4) == 0:
        description += " Geleverd in een doos met een korte onderhoudsflyer."
    return name, description, attributes, label


def old_labels():
    paths = list((TASK / "datasets/syntheticdata").glob("*.jsonl"))
    paths.extend(path for path in OUTPUT.glob("*.jsonl") if not path.name.startswith(DATASET))
    paths.extend((TASK / "datasets/checkdata/golden").glob("*.jsonl"))
    return {entry["expected"] for file in paths for entry in read_jsonl(file)
            if isinstance(entry.get("expected"), str) and entry["expected"].count("/") == 3}


def construct(catalog, sources):
    counts = proportions(sources, catalog)
    planned = set().union(*(set(weights) for weights in counts.values()))
    previous = old_labels()
    groups = group_labels(catalog, planned, previous)
    confirmation = split_groups(groups, counts, previous)
    partitions = {"development": [], "confirmation": []}
    seen = set()
    equivalent = defaultdict(list)
    for leaf in catalog.leaves:
        equivalent[" ".join(terms(catalog.nodes[leaf]["nl-NL"]))].append(leaf)
    unresolved_leaves = set()
    for alternatives in equivalent.values():
        if len(alternatives) > 1:
            contexts = {FAMILY_CONTEXT.get(leaf.rsplit("/", 1)[0]) for leaf in alternatives}
            if None in contexts or len(contexts) != len(alternatives):
                unresolved_leaves.update(alternatives)
    sequence = 0
    for index, (source, weights) in enumerate(counts.items(), 1):
        for leaf, amount in sorted(weights.items()):
            group = groups[leaf]
            split = "confirmation" if group in confirmation else "development"
            for position in range(amount):
                sequence += 1
                rng = Random(f"{SEED}/{index}/{leaf}/{position}")
                draw = rng.randrange(100)
                style = "insufficient" if leaf == "unmapped" or draw < 12 else (
                    "catalog-wording" if draw < 35 else "structured" if draw < 70 else "paraphrase")
                for _ in range(150):
                    name, description, attributes, label = sample_evidence(catalog, leaf, source, rng, style)
                    evidence_key = " ".join(terms(" ".join((name, description, *attributes.values()))))
                    if evidence_key not in seen:
                        break
                else:
                    raise ValueError(f"Evidence variation exhausted for {source}/{leaf}")
                seen.add(evidence_key)
                unresolved = label is not None and leaf in unresolved_leaves
                expected = None if style == "insufficient" or unresolved else leaf
                parent = "/".join(leaf.split("/")[:2])
                partitions[split].append({
                    "id": f"SYN-SAMPLE-{sequence:05}", "group": group, "catalog_family": leaf.rsplit("/", 1)[0],
                    "format": sources[source]["format"], "language": "nl-NL",
                    "segment": catalog.nodes.get(parent, {}).get("nl-NL", "unmapped"),
                    "source_profile": f"supplier-{index:02}", "evidence_case": style,
                    "expected": expected, "label_status": "unresolved" if unresolved else "synthetic", "catalog_label": label,
                    "rationale": ("The catalog repeats the normalized wording across leaves. Excluded from exact and abstention scoring."
                                  if unresolved else "Insufficient evidence identifies the intended review outcome."
                                  if expected is None else "Construction uses the pinned catalog description and explicit variant evidence."),
                    "evidence_key": evidence_key,
                    "input": {"name": name, "description": description, "attributes": attributes},
                })
    validate_split_groups(partitions, lambda row: (row["group"], row["evidence_key"]))
    if any(row["group"] in {groups[leaf] for leaf in previous}
           for row in partitions["confirmation"]):
        raise ValueError("A previously used catalog label group reached the held-out split")
    return partitions, counts


def publish(catalog, profile_data):
    if profile_data["catalog"] != catalog.version:
        raise ValueError("Supplier profile and pinned catalog versions differ")
    partitions, counts = construct(catalog, profile_data["sources"])
    for split, rows in partitions.items():
        path = OUTPUT / f"{DATASET}-{split}.jsonl"
        data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"Refusing to overwrite a frozen dataset revision: {path.name}")
        path.write_bytes(data)
        groups = Counter(row["group"] for row in rows)
        write_json(path.with_suffix(".manifest.json"), {
            "dataset_id": path.stem, "version": "3.0.0", "split": split, "seed": SEED,
            "records": len(rows), "catalog_version": catalog.version, "sha256": digest(path),
            "source_profile_sha256": profile_data["sha256"], "eligible": sum(row["expected"] is not None for row in rows),
            "unresolved": sum(row["label_status"] == "unresolved" for row in rows),
            "deliberate_review": sum(row["expected"] is None and row["label_status"] == "synthetic" for row in rows),
            "groups": len(groups), "largest_group": max(groups.values(), default=0),
            "breakdown": {axis: dict(Counter(row[axis] for row in rows)) for axis in
                          ("format", "language", "source_profile", "evidence_case", "catalog_family", "segment")},
            "distribution": "Sample counts proportional to source article counts and source level-3 annotation counts. Up to a third of each family explores catalog siblings.",
            "label_basis": "Supplier annotations are aggregate sampling hints. Product descriptions are synthetic, with expected outcomes grounded in the pinned catalog.",
            "partitioning": "Equivalent catalog label groups and evidence keys are disjoint. Earlier training and evaluation label groups are ineligible for confirmation.",
            "limitations": "Supplier exports are Dutch and dominated by clothing. Catalog-informed templates do not estimate real-world accuracy. Repeated classes and construction styles induce correlation.",
        })
        print(split, len(rows), len(groups), max(groups.values(), default=0))
    print("Source quotas", {name: sum(values.values()) for name, values in counts.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--generate", action="store_true", help="Generate the frozen sets from the saved profile")
    args = parser.parse_args()
    manifest = read_json(BUNDLE / "manifest.json")
    catalog = Catalog(BUNDLE / manifest["catalog"]["path"])
    if args.generate:
        profile_data = read_json(args.profile)
        publish(catalog, {**profile_data, "sha256": digest(args.profile)})
        return
    sources = profile(TASK / "input/DirtyInputData", catalog)
    write_json(args.profile, {"catalog": catalog.version, "sources": sources})
    for name, result in sources.items():
        print(name, *(result[key] for key in ("articles", "class_group_links", "unmapped_articles")))


if __name__ == "__main__":
    main()
