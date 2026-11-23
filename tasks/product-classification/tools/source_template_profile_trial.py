"""Measure repeated descriptive fragments across the registered training-only source groups."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from time import monotonic
import unicodedata

from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from long_trial import TASK, page


TITLE_FIELDS = {"articlename", "article name", "name", "productname", "product name", "product", "title"}
SEARCHED_FIELDS = {"description", "group description", "article description", "specification", "specificationheader",
                   "specificationfooter", "specification header", "specification footer", "product description"}
NUMBERED_NOTE = re.compile(r"specification [0-9]+")
PHRASE_DELIMITER = re.compile(r"(?<=[.!?;])\s+(?=\S)")
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def normal(phrase):
    return " ".join(unicodedata.normalize("NFKC", phrase).strip().casefold().split())


def phrase_features(evidence):
    title = ""
    repeated = set()
    for field in evidence.split(" | "):
        name, marker, content = field.partition(": ")
        if not marker:
            continue
        label = normal(name)
        if not title and label in TITLE_FIELDS:
            title = " ".join(WORD.findall(normal(content))[:4])
        if label not in SEARCHED_FIELDS and not NUMBERED_NOTE.fullmatch(label):
            continue
        for piece in PHRASE_DELIMITER.split(content):
            phrase = normal(piece)
            if 45 <= len(phrase) <= 320 and not any(char.isdecimal() for char in phrase) and len(WORD.findall(phrase)) >= 8:
                repeated.add((label, phrase))
    return title, repeated


def approved_training_archive(descriptor, session, catalog):
    path = TASK / "datasets/source-pools" / f"{identifier(descriptor['name'])}.manifest.json"
    if digest(path) != descriptor["sha256"]:
        raise ValueError("The registered data pool changed")
    manifest = read_json(path)
    if manifest["id"] != descriptor["name"] or manifest["catalog_version"] != catalog:
        raise ValueError("Unexpected data generation catalog or source pool")
    for source, fingerprint in manifest["source_inventory"].items():
        if fingerprint["sha256"] != session["source_profile"][source]["sha256"]:
            raise ValueError("The training pool came from a different source export")
    training = manifest["pools"]["training_pool"]
    archive = (ROOT / manifest["storage"] / training["path"]).resolve()
    if not archive.is_relative_to(ROOT / ".artifacts/source-pools") or digest(archive) != training["sha256"]:
        raise ValueError("The training-only archive changed")
    return archive, training["groups"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=float)
    args = parser.parse_args()
    spec = read_json(args.spec)
    number, folder = spec["round"], args.spec.parent
    session = read_json(folder / "progress.json")
    prepared = read_json(TASK / "experiments/sessions" / f"{identifier(spec['session'])}-start.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    controls = spec["evidence_template_profile"]
    sources = Counter()
    counts = Counter()
    frequency = defaultdict(Counter)
    variety = defaultdict(dict)
    groups = set()
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "metrics": {},
              "started_at": now(), "device": "cpu", "release_eligible": False}

    def publish(phase):
        result.update(phase=phase, updated_at=now(), source_template_profile={
            "counts": counts, "source_groups": sources})
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    publish("Profiling repeated descriptions on the training-only group archives")
    checkpoint = monotonic()
    for descriptor in controls["pools"]:
        path, expected_count = approved_training_archive(descriptor, prepared, spec["catalog_version"])
        observed = 0
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                if monotonic() >= args.deadline - 20:
                    raise TimeoutError("The profile did not cover every approved training group")
                row = json.loads(line)
                if row["group_key"] in groups or row["label_status"] != "unreviewed":
                    raise ValueError("The training pool contains an unexpected repeated group or label")
                groups.add(row["group_key"])
                source = row["source_file"]
                sources[source] += 1
                observed += 1
                counts["groups"] += 1
                title, phrases = phrase_features(row["article"]["evidence"])
                counts["groups_with_evidence_fragments"] += bool(phrases)
                title_key = sha256(title.encode()).digest()[:8] if title else None
                for phrase in phrases:
                    frequency[source][phrase] += 1
                    if title_key:
                        found = variety[source].setdefault(phrase, set())
                        if len(found) < controls["distinct_titles"]:
                            found.add(title_key)
                if monotonic() - checkpoint >= 15:
                    checkpoint = monotonic()
                    publish(f"Profiled {counts['groups']:,} training groups without category annotations")
        if observed != expected_count:
            raise ValueError("The training group archive is incomplete")

    private = folder / f"source-template-repeats-{number:02}.jsonl"
    eligible = Counter()
    with private.open("x", encoding="utf-8") as stream:
        for source, phrases in frequency.items():
            ranked = [(key, size, len(variety[source].get(key, ()))) for key, size in phrases.items()
                      if size >= controls["minimum_groups"] and size / sources[source] >= controls["minimum_frequency"]]
            ranked = sorted((value for value in ranked if value[2] >= controls["distinct_titles"]),
                            key=lambda item: (-item[1], item[0]))
            for (field, phrase), count, titles in ranked[:controls["maximum_candidates_per_source"]]:
                entry = {"source": source, "field": field, "phrase": phrase,
                         "phrase_sha256": sha256(f"{field}\0{phrase}".encode()).hexdigest(),
                         "groups": count, "minimum_title_fingerprints": titles}
                stream.write(json.dumps(entry) + "\n")
                eligible[source] += 1
    result["private_repeats"] = {"path": private.relative_to(ROOT).as_posix(), "sha256": digest(private),
                                "candidates_per_source": eligible, "provisional": True}
    result.update(status="measured", finished_at=now())
    publish("Saved local high-frequency fragments for independent Teacher review")


if __name__ == "__main__":
    main()
