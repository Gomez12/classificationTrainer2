"""Measure literal catalog evidence independently of supplier annotations."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import re
from time import monotonic
from unicodedata import normalize

from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from long_trial import TASK, page


TITLE_FIELDS = {"name", "articlename", "title", "designation", "productname"}
DETAIL_FIELDS = {"description", "description1", "designation", "shortdescription"}
WORDS = re.compile(r"[^\W_]+", re.UNICODE)


def tokens(text):
    return tuple(WORDS.findall(normalize("NFC", text.casefold())))


def index(nodes):
    names = defaultdict(set)
    for key, descriptions in nodes.items():
        if key.count("/") != 3:
            continue
        for text in descriptions.values():
            phrase = tokens(text)
            if 2 <= len(phrase) <= 6 and sum(word.isalpha() for word in phrase) >= 2:
                names[phrase].add(key)
    return {phrase: next(iter(paths)) for phrase, paths in names.items() if len(paths) == 1}


def matches(text, names):
    words = tokens(text)
    found = {}
    for start in range(len(words)):
        for width in range(min(len(words) - start, 6), 1, -1):
            phrase = words[start:start + width]
            if key := names.get(phrase):
                found[key] = max(found.get(key, 0), width)
                break
    return found


def fields(evidence):
    titles, details = [], []
    for part in evidence.split(" | "):
        field, sep, value = part.partition(": ")
        field = field.casefold()
        if sep and field in TITLE_FIELDS:
            titles.append(value)
        if sep and (field in DETAIL_FIELDS or re.fullmatch(r"specification [0-9]+", field)):
            details.append(value)
    return titles, details


def evidence_route(evidence, names):
    titles, details = fields(evidence)
    a, b = {}, {}
    for title in titles:
        a.update(matches(title[:400], names))
    for detail in details:
        b.update(matches(detail[:800], names))
    if len(a) != 1:
        return None, "conflicting_title" if a else "no_title_match"
    key = next(iter(a))
    if b.keys() - {key}:
        return key, "conflicting_details"
    if key in b:
        independent_wording = any(tokens(title) != tokens(detail) for title in titles for detail in details)
        return key, "repeated_phrase" if independent_wording else "identical_fields"
    return key, "title_only"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    run = spec["round"]
    progress = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    catalog_file = TASK / "references/catalogs" / f"{identifier(spec['catalog_version'])}.json.gz"
    if digest(catalog_file) != spec["scale"]["catalog_sha256"]:
        raise ValueError("Catalog changed since session preparation")
    with gzip.open(catalog_file, "rt", encoding="utf-8") as file:
        names = index(json.load(file)["nodes"])
    totals, by_source, by_language, families = Counter(), defaultdict(Counter), defaultdict(Counter), defaultdict(set)
    started = monotonic()
    result = {"round": run, "hypothesis": spec["hypothesis"], "metrics": {}, "started_at": now(),
              "status": "running", "release_eligible": False}
    output = folder / f"source-evidence-{run:02}.jsonl.gz"

    def publish(status, phase):
        result.update(status=status, phase=phase, updated_at=now(), source_pool_evidence={
            "counts": totals, "sources": by_source, "languages": by_language,
            "families": {key: len(items) for key, items in families.items()},
            "unique_catalog_phrases": len(names), "elapsed_seconds": round(monotonic() - started, 3),
            "verified_labels": 0,
        })
        if status == "completed":
            result["source_pool_evidence"]["private_candidates"] = {
                "path": output.relative_to(ROOT).as_posix(), "sha256": digest(output),
            }
        write_json(folder / f"result-{run:02}.json", result)
        page(report, progress, result)

    publish("running", "Measuring literal catalog evidence across sealed training pools")
    with gzip.open(output, "xt", encoding="utf-8") as candidates:
        for name, checksum in spec["scale"]["pools"].items():
            manifest_path = TASK / "datasets/source-pools" / f"{identifier(name)}.manifest.json"
            if digest(manifest_path) != checksum:
                raise ValueError(f"Pool manifest changed: {name}")
            manifest = read_json(manifest_path)
            pool = manifest["pools"]["training_pool"]
            archive = ROOT / manifest["storage"] / pool["path"]
            if not archive.resolve().is_relative_to(ROOT / ".artifacts/source-pools") or digest(archive) != pool["sha256"]:
                raise ValueError(f"Pool archive changed: {name}")
            size = 0
            with gzip.open(archive, "rt", encoding="utf-8") as records:
                for line in records:
                    if monotonic() >= args.deadline - 12:
                        publish("partial", "Bounded run reached the reporting checkpoint")
                        return
                    row = json.loads(line)
                    article = row["article"]
                    hint = row.get("unverified_supplier_hint")
                    key, route = evidence_route(article["evidence"], names)
                    disposition = "unannotated" if not hint else "agrees" if hint == key else "different"
                    for counts in (totals, by_source[row["source_file"]], by_language[article["language"]]):
                        counts.update(("groups", route))
                        if hint:
                            counts["supplier_hints"] += 1
                        if key:
                            counts[f"{route}:{disposition}"] += 1
                    if key:
                        families[route].add(key.rsplit("/", 1)[0])
                        candidates.write(json.dumps({
                            "pool": name, "group": row["group_key"], "source": row["source_file"],
                            "language": article["language"], "evidence": article["evidence"],
                            "leaf": key, "supplier_hint": hint, "route": route, "disposition": disposition,
                        }, ensure_ascii=False) + "\n")
                    size += 1
                    if totals["groups"] % 25000 == 0:
                        publish("running", f"Scanned {totals['groups']:,} candidate training groups")
            if size != pool["groups"]:
                raise ValueError(f"Unexpected group count in {name}")
    publish("completed", "Catalog evidence scan complete. Candidate labels require Teacher review.")


if __name__ == "__main__":
    main()
