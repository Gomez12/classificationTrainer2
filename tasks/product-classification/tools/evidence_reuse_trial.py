"""Count exact duplicate normalized evidence in previously verified XML streams."""

import argparse
from collections import Counter, OrderedDict
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic
from typing import NamedTuple

from framework.experiments.runner import now
from framework.methodology.state import digest, read_json, write_json
from long_trial import TASK, page
from normalized_source_cache import stream_cache


class CachedProduct(NamedTuple):
    source: str
    location: str
    product_id: str
    supplier_id: str | None
    evidence: str
    language: str
    reason: str | None


def remember(cache, fingerprint, group, capacity):
    previous = cache.pop(fingerprint, None)
    cache[fingerprint] = group
    if len(cache) > capacity:
        cache.popitem(last=False)
    return previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    progress = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    start = read_json(TASK / "experiments/sessions" / f"{spec['session']}-start.json")
    deadline = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=12)
    result = {"round": spec["round"], "hypothesis": spec["hypothesis"], "status": "running", "device": "cpu",
              "started_at": now(), "metrics": {}, "normalized_evidence_reuse": {},
              "measurement": "Exact prior normalized evidence and input locale in source order. No model execution."}

    def publish(phase):
        result.update(phase=phase, updated_at=now(),
                      peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{spec['round']:02}.json", result)
        page(report, progress, result)

    publish("Verifying both normalized archive streams and their original source fingerprints")
    cache = spec["cache_reference"]
    path = (TASK / cache["path"]).resolve()
    if not path.is_relative_to(TASK / "experiments/artifacts") or digest(path) != cache["sha256"]:
        raise ValueError("The expected source-cache manifest changed")
    verified = read_json(path)["artifacts"]
    sizes = tuple(spec["lru_capacities"])
    if not sizes or len(set(sizes)) != len(sizes) or min(sizes) < 1 or max(sizes) > 4096:
        raise ValueError("The memoization probe needs bounded explicit LRU capacities")

    complete = True
    for name in spec["sources"]:
        descriptor = verified[name]
        profile = start["source_profile"][name]
        if (descriptor["articles"], descriptor["groups"], descriptor["source_sha256"]) != (
                profile["articles"], profile["groups"], profile["sha256"]):
            raise ValueError("A current input source differs from the previously normalized stream")
        caches = {size: OrderedDict() for size in sizes}
        seen, groups = set(), set()
        counts = Counter()
        previous = None
        packed = {"counts": counts, "cache_sha256": descriptor["sha256"], "source_sha256": profile["sha256"],
                  "parser_manifest_sha256": descriptor["parser_manifest_sha256"], "complete": False}
        result["normalized_evidence_reuse"][name] = packed
        for group, product in stream_cache(descriptor, name, profile["sha256"],
                                           descriptor["parser_manifest_sha256"], CachedProduct):
            counts["source_articles"] += 1
            groups.add(group)
            if counts["source_articles"] % 25000 == 0:
                if monotonic() >= args.deadline - 12 or datetime.now(timezone.utc) >= deadline:
                    complete = False
                    break
                if counts["source_articles"] % 100000 == 0:
                    publish(f"Counting exact evidence reuse · {name} · {counts['source_articles']:,} articles")
            if product.reason or not product.evidence.strip():
                previous = None
                continue
            counts["valid_evidence_rows"] += 1
            fingerprint = sha256((product.language + "\0" + product.evidence).encode()).digest()
            counts["exact_repeat"] += fingerprint in seen
            counts["adjacent_repeat"] += fingerprint == previous
            seen.add(fingerprint)
            previous = fingerprint
            for size, window in caches.items():
                if (earlier := remember(window, fingerprint, group, size)) is not None:
                    counts[f"lru{size}_hits"] += 1
                    counts[f"lru{size}_same_group_hits"] += earlier == group
        counts["groups"] = len(groups)
        counts["distinct_evidence_locale"] = len(seen)
        packed["complete"] = complete and (counts["source_articles"], counts["groups"]) == (
            profile["articles"], profile["groups"])
        complete &= packed["complete"]
        publish(f"Saved the exact normalized evidence inventory for {name}")
        if not complete:
            break
    result["status"] = "measured" if complete else "partial"
    publish("Saved full archive repeat prevalence and fixed-size cache bounds")


if __name__ == "__main__":
    main()
