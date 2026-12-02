"""Evaluate independent technical evidence for two native duplicate-caption errors."""

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, read_json, write_json
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher_context_prior import verify
from teacher_explicit_review import ExplicitReview, update
from teacher_five_scope import decision
from teacher_wide_numeric import Catalog
from teacher_wide_order_stability import pair


VOLTAGE = re.compile(r"(?:380|400|415)\s*v")
MOTOR = re.compile(r"[0-9]+(?:[.,][0-9]+)?\s*kw")
WEIGHT = re.compile(r"([0-9]+(?:[.,][0-9]+)?)\s*kg")
BATTERY = re.compile(r"\b(?:battery|cordless|li-ion|rechargeable)\b", re.IGNORECASE)
AMBIGUITY = re.compile(r"\b(?:sold separately|for reference only|not included|optional|variant [ab])\b", re.I)


def fields(evidence):
    result = defaultdict(set)
    for text in evidence.split(" | "):
        name, separator, value = text.partition(": ")
        if separator and value.strip():
            result[literal(name)].add(literal(value))
    return {name: next(iter(values)) for name, values in result.items() if len(values) == 1}


def machine_evidence(data, evidence):
    mass = WEIGHT.fullmatch(data.get("weight", ""))
    return (data.get("name") == "polishing machine"
            and VOLTAGE.fullmatch(data.get("voltage", ""))
            and MOTOR.fullmatch(data.get("engine power", data.get("motor power", "")))
            and mass and float(mass[1].replace(",", ".")) >= 10
            and not BATTERY.search(evidence))


def tapping_evidence(data):
    shank = data.get("shank type", "")
    return (data.get("name", "").startswith("quick change tap chuck")
            and data.get("kind") == "quick change tap chuck"
            and "morse taper" in shank and re.search(r"\bdin 228\b", shank)
            and re.search(r"\bm\d+\b", data.get("clamping range (ø)", "")))


def route(catalog, guard, article, current):
    evidence, language, menu = (article[field] for field in ("evidence", "language", "paths"))
    if (not current or catalog.language(language) != "en" or AMBIGUITY.search(evidence)
            or guard.applies(evidence, language, menu)):
        return current
    label = literal(catalog.nodes[current]["en"])
    if label not in {"polishing machine", "tap chuck"}:
        return current
    candidates = [path for path in menu if literal(catalog.nodes[path]["en"]) == label]
    if len(candidates) < 2:
        return current
    data = fields(evidence)
    outer = catalog.labels(current, "en")[1:3]
    if label == "polishing machine" and outer[0] == "Battery Powered Tools" and machine_evidence(data, evidence):
        target = ("Stationary machines", "Bench grinders")
    elif label == "tap chuck" and outer[1] == "Impact socket spanner accessories" and tapping_evidence(data):
        target = ("Clamping tools", "Tap chucks")
    else:
        return current
    destinations = [path for path in candidates if tuple(catalog.labels(path, "en")[1:3]) == target]
    return destinations[0] if len(destinations) == 1 else current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    verify(config)
    start = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    guard = ExplicitReview(catalog)
    outcomes = {}
    for name, entry in config["cohorts"].items():
        source = read_json(ROOT / entry["source"])
        book = read_json(ROOT / entry["scores"])
        if (book["catalog"], book["adapters"]["reference"], book["width"]) != (
                catalog.version, config["reference"], config["width"]):
            raise ValueError("Input is not a compatible score book")
        panel = entry["panel"]
        blended = pair(*(book["panels"][panel + suffix]["cases"] for suffix in ("", "-alternate")), "reference", .5)
        metrics = {method: Counter(eligible=0, exact=0, wrong=0, abstained=0, controls=0, reviewed=0)
                   for method in ("reference", "technical-proof")}
        edits = []
        for article, row in zip(source, blended, strict=True):
            if any(article[field] != row[field] for field in ("id", "paths", "expected")):
                raise ValueError("Mismatched baseline source or menu")
            previous = decision(row)
            challenger = route(catalog, guard, article, previous)
            update(metrics["reference"], article["expected"], previous)
            update(metrics["technical-proof"], article["expected"], challenger)
            if challenger != previous:
                edits.append({"id": article["id"], "expected": article["expected"],
                              "before": previous, "after": challenger})
        outcomes[name] = {"metrics": metrics, "changes": edits, "cases": len(source)}
    write_json(ROOT / config["output"], {"cohorts": outcomes, "paired_cases": sum(x["cases"] for x in outcomes.values()),
                                         "seconds": perf_counter() - start})


if __name__ == "__main__":
    main()
