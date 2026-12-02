"""Propose a reading queue from representative German source records."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from itertools import islice
from pathlib import Path
from time import perf_counter

from framework.methodology.state import digest, read_json, write_json
from runtime.catalog import Catalog, terms
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.downloaded_supplier import records_for

ROOT = Path("assets/sessions/teacher-five-hour-20261202")
OUTPUT = ROOT / "24-german-native-screen"
SOURCES = (
    "Download/ASSMANN_AEG_BMEcat_DE_2026-11-27.xml",
    "Download/KAISER2027_BMEcat5_ETIM10_20270101_OD_D.xml",
    "Download/LTS_BMEcat_9.0_2026-11-23_de.xml",
    "Download/Siblik_BMECAT_ETIM_AGRO.xml",
    "Download/Siblik_BMECAT_ETIM_FERMAX.xml",
    "Download/Siblik_BMECAT_ETIM_MENNEKES.xml",
    "Download/Siblik_BMECAT_ETIM_E_MOBILITY.xml",
    "Download/Siblik_BMECAT_ETIM_FISCHER.xml",
    "Download/ifm_DE_BMEcat_2005_DEU_eclass81.xml",
    "Download/DataNorm4_2026-10_EGH-SUJ/DataNorm4_2026-10_EGH_KurztextinklTyp-SUJ.001",
)


def group(path):
    return path.rsplit("/", 1)[0]


def initialize():
    global CAPTIONS, PROTECTED, PROFILE, CATALOG
    profile = read_json(ROOT / "intake.json")["files"]
    PROFILE = {name.removeprefix("DirtyInputData/"): item for name, item in profile.items()}
    CATALOG = Catalog(Path("references/catalogs/ezbase-2c326a7942e50dfe69df.json.gz"))
    guard = read_json(Path("datasets/checkdata/million-training-exclusions-v1.manifest.json"))
    training = read_json(ROOT / "12-native-weighted-training/training.json")
    protected = set(guard["family_ids"]) | {row["family"] for row in training}
    protected.update(read_json(ROOT / "07-large-training/prepare-config.json")["held_out_families"])
    prior = read_json(Path("experiments/configs/teacher-breadth-first-2h-20261202-locked-confirmation-selection.json"))
    from framework.methodology.state import ROOT as REPOSITORY
    for entry in prior["panels"].values():
        for row in read_json(REPOSITORY / entry["path"]):
            if expected := row["expected"]:
                protected.add(group(expected))
    PROTECTED = protected | {group(leaf) for leaf in guard["blocked_leaves"]}
    aliases = defaultdict(set)
    for leaf in CATALOG.leaves:
        caption = tuple(terms(CATALOG.nodes[leaf]["de"]))
        if 1 <= len(caption) <= 12:
            aliases[caption].add(leaf)
    CAPTIONS = {caption: next(iter(paths)) for caption, paths in aliases.items() if len(paths) == 1}


def candidates(words, prefix):
    hits = []
    for width in range(min(10, len(words)), 1, -1):
        for offset in range(min(prefix, len(words) - width + 1)):
            if path := CAPTIONS.get(words[offset:offset + width]):
                hits.append((width, -offset, path))
        if hits:
            return sorted(hits, reverse=True)
    return []


def inspect(relative):
    path = Path("input/DirtyInputData") / relative
    metadata = PROFILE[relative]
    if digest(path) != metadata["sha256"]:
        raise ValueError(f"Supplier source changed: {relative}")
    rows = defaultdict(list)
    stats = Counter()
    cap = 11000
    for record in islice(records_for(path, {}), cap):
        stats["articles"] += 1
        if record.reason or not record.product_id:
            continue
        names, descriptions = [], []
        for segment in record.evidence.split(" | "):
            key, sep, value = segment.partition(": ")
            if sep and key == "Name":
                names.append(tuple(terms(value))[:32])
            elif sep and key == "Description":
                descriptions.append(tuple(terms(value))[:60])
        if len(names) != 1:
            continue
        title, = names
        echo = {hit[2] for description in descriptions for hit in candidates(description, 12)}
        proposals = candidates(title, 8)
        direct = CAPTIONS.get(title)
        if direct and not proposals:
            proposals = [(len(title), 0, direct)]
        if not proposals or len({proposal[2] for proposal in proposals}) != 1:
            continue
        strength, offset, leaf = proposals[0]
        if group(leaf) in PROTECTED or (not direct and strength < 3 and leaf not in echo):
            continue
        if echo and leaf not in echo:
            continue
        value = {"id": sha256(f"{relative}|{record.product_id}".encode()).hexdigest(),
                 "source": relative, "source_group": metadata.get("supplier_group"),
                 "format": metadata["format"], "language": "de", "catalog_path": leaf,
                 "catalog_family": group(leaf), "evidence": record.evidence,
                 "path_captions": CATALOG.labels(leaf, "de"), "name_exact": direct == leaf,
                 "description_support": leaf in echo, "match_terms": strength}
        rows[group(leaf)].append(value)
    chosen = [min(items, key=lambda row: (not row["description_support"], not row["name_exact"],
              -row["match_terms"], -min(680, len(row["evidence"])), row["id"])) for items in rows.values()]
    stats["candidate_articles"] = sum(map(len, rows.values()))
    stats["candidate_catalog_families"] = len(chosen)
    return relative, stats, chosen


def main():
    started = perf_counter()
    output, coverage = [], {}
    with ProcessPoolExecutor(max_workers=4, initializer=initialize) as pool:
        tasks = [pool.submit(inspect, source) for source in SOURCES]
        for finished in as_completed(tasks):
            source, stats, proposed = finished.result()
            output.extend(proposed)
            coverage[source] = stats
            print(source, dict(stats), flush=True)
    output.sort(key=lambda row: (row["catalog_family"], row["source"], row["id"]))
    write_json(OUTPUT / "private-review-queue.json", output)
    write_json(OUTPUT / "results.json", {"sources": coverage, "candidate_source_groups": len(output),
       "candidate_catalog_families": len({row["catalog_family"] for row in output}),
       "article_count": sum(report["articles"] for report in coverage.values()), "seconds": perf_counter() - started,
       "queue_sha256": digest(OUTPUT / "private-review-queue.json"),
       "catalog_sha256": digest(Path("references/catalogs/ezbase-2c326a7942e50dfe69df.json.gz")),
       "scope": "Exact German caption proposals only; all labels require Teacher review."})


if __name__ == "__main__":
    main()
