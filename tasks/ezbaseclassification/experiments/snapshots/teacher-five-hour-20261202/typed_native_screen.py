"""Build original-source reading lists from typed ETIM and EZ-base evidence."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from time import perf_counter

from framework.methodology.state import digest, read_json, write_json
from runtime.catalog import terms

started = perf_counter()
base = Path("assets/sessions/teacher-five-hour-20261202")
work = base / "34-typed-native-label-review"
source = base / "33-bmecat-etim-features/private-technical-reading-list.json"
receipt = read_json(source.with_name("results.json"))
if digest(source) != receipt["queue_sha256"]:
    raise ValueError("Typed source evidence changed")
catalog = Path("references/catalogs/ezbase-2c326a7942e50dfe69df.json.gz")
with gzip.open(catalog) as stream:
    nodes = json.load(stream)["nodes"]
training = [Path("assets/sessions/teacher-wide-numeric-30m-20261202/frozen/training.json")]
training += [base / name / "training.json" for name in
             ("07-large-training", "12-native-weighted-training", "27-distributed-field-fit")]
seen_in_training = {path.rsplit("/", 1)[0] for filename in training for item in read_json(filename)
                    for path in (item["source_leaf"], *item["paths"])}
index = defaultdict(list)
for path, labels in nodes.items():
    if path.count("/") != 3:
        continue
    german_head, _, _ = labels["de"].partition(", ")
    _, comma, qualifier = labels["en"].partition(", ")
    head = tuple(terms(german_head))
    qualification = frozenset(terms(qualifier))
    if comma and head and qualification and not set(head).intersection({"teil", "zubehor"}):
        index[head[0]].append((head, qualification, path))
winners, seen_source = [], set()
stats = Counter()
for source_row in read_json(source):
    name_field = source_row["native_evidence"].split(" | ", 1)[0].partition(": ")[2]
    title_words = tuple(terms(name_field))[:32]
    attrs = source_row["attributes"]
    attribute_terms = {word for fact in attrs for word in terms(fact["value"] + " " + fact["unit"])
                       if word not in {"yes", "no", "other"}}
    stats["scanned"] += 1
    matches = []
    for i, anchor in enumerate(title_words):
        for head, qualifier, path in index.get(anchor, ()):
            if title_words[i:i + len(head)] == head and qualifier <= attribute_terms:
                matches.append((len(head), len(qualifier), path, qualifier))
    if not matches:
        continue
    level = max((m[0], m[1]) for m in matches)
    paths = {m[2] for m in matches if m[:2] == level}
    if len(paths) != 1:
        stats["ambiguous_candidates"] += 1
        continue
    _, _, selected, qualifier = max(matches, key=lambda item: item[:2])
    family = selected.rsplit("/", 1)[0]
    key = (source_row["source"], family)
    if key in seen_source:
        continue
    seen_source.add(key)
    winners.append({**source_row, "suggested": selected, "family": family,
                    "family_seen_in_training": family in seen_in_training,
                    "official_labels": nodes[selected],
                    "related_attributes": [item for item in attrs if qualifier.intersection(terms(item["value"] + " " + item["unit"]))]})
queue = work / "private-adjudication-queue.json"
write_json(queue, winners)
write_json(work / "results.json", {"scanned": stats["scanned"], "suggestions": len(winners),
    "ambiguous_candidates": stats["ambiguous_candidates"], "unique_families": len({row["family"] for row in winners}),
    "unseen_families": len({row["family"] for row in winners if not row["family_seen_in_training"]}),
    "source_counts": Counter(row["source"] for row in winners), "seconds": perf_counter() - started,
    "queue_sha256": digest(queue), "source_sha256": digest(source),
    "scope": "Title and official attribute facts provide only candidate paths. Independent labels require Teacher adjudication."})
