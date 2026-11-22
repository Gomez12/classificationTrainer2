"""Draw private, group-disjoint sampling pools from the profiled DirtyInput inventory."""

import argparse
from array import array
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
import gzip
from hashlib import sha256
from importlib import import_module
from io import StringIO, TextIOWrapper
import json
from math import isqrt
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from unicodedata import normalize

from archive_trial import reader
from cross_source_sample_trial import source_records
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from normalized_source_cache import stream_cache
from tabular_archive_sampling_trial import catalog_hints, normalize_label


TASK = ROOT / "tasks/product-classification"
STORAGE = ROOT / ".artifacts/source-pools/product-classification"
SHARED_EXPORTS = {"ZIP-WebshopXML", "ZIP-supplier-TSV"}
FALLBACK = re.compile(r"^(?:group|article|product|row|sheet[^:]*):\d+$", re.I)
WORDS = re.compile(r"[^\W\d_]+")
HAS_NUMBER = re.compile(r"\d")
TITLES = {"name", "naam", "articlename", "productname", "productnaam", "description", "title", "designation"}


@dataclass(slots=True)
class Representative:
    source: str
    group: str
    location: str
    supplier: str
    language: str
    caption: str
    hint: str | None
    product: object


class Groups:
    def __init__(self):
        self.parents = array("I")
        self.aliases = {}
        self.rows = []
        self.blocked = set()

    def add(self):
        index = len(self.parents)
        self.parents.append(index)
        self.rows.append(None)
        return index

    def root(self, index):
        while self.parents[index] != index:
            self.parents[index] = self.parents[self.parents[index]]
            index = self.parents[index]
        return index

    def connect(self, index, alias):
        other = self.aliases.setdefault(alias, index)
        left, right = self.root(index), self.root(other)
        if left != right:
            self.parents[max(left, right)] = min(left, right)


def stable_hash(*parts):
    return sha256("\0".join(parts).encode()).digest()


def evidence_key(evidence):
    return stable_hash(normalize("NFC", evidence.casefold()))


def previous_pools(versions):
    groups, locators, identities, evidence = set(), set(), set(), set()
    fingerprints = {}
    for version in dict.fromkeys(map(identifier, versions)):
        path = TASK / "datasets/source-pools" / f"{version}.manifest.json"
        manifest = read_json(path)
        folder = (STORAGE / version).resolve()
        if (manifest["id"] != version or not folder.is_relative_to(STORAGE)
                or (ROOT / manifest["storage"]).resolve() != folder):
            raise ValueError(f"Published pool storage differs for {version}")
        for pool in manifest["pools"].values():
            archive = (folder / pool["path"]).resolve()
            if not archive.is_relative_to(folder) or digest(archive) != pool["sha256"]:
                raise ValueError(f"Published pool file changed for {version}")
            with gzip.open(archive, "rt", encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    article = row["article"]
                    groups.add(bytes.fromhex(row["group_key"]))
                    locators.add((row["source_file"], article["location"]))
                    evidence.add(evidence_key(article["evidence"]))
                    if article["supplier_id"]:
                        identities.add(stable_hash("supplier-item", article["supplier_id"].casefold(),
                                                   article["product_id"].casefold()))
        fingerprints[version] = digest(path)
    return groups, locators, identities, evidence, fingerprints


def category_index(catalog):
    phrases = defaultdict(set)
    for leaf in catalog.leaves:
        for label in filter(None, catalog.nodes[leaf].values()):
            words = tuple(WORDS.findall(label.casefold())[:3])
            if words and len(words[0]) >= 4:
                phrases[words].add(leaf.split("/", 1)[0])
    return {phrase: next(iter(branches)) for phrase, branches in phrases.items() if len(branches) == 1}


def category(caption, phrases):
    words = WORDS.findall(caption.casefold())[:12]
    for width in (3, 2, 1):
        matches = {phrases[phrase] for start in range(len(words) - width + 1)
                   if (phrase := tuple(words[start:start + width])) in phrases}
        if matches:
            return next(iter(matches)) if len(matches) == 1 else "unknown"
    return "unknown"


def title(product):
    first = ""
    for piece in product.evidence.split(" | "):
        field, _, value = piece.partition(": ")
        if value and field.casefold() in TITLES:
            if field.casefold() != "description":
                return value
            first = value
    return first


def table_stream(path, kind, archives, table):
    context = archives.supplier_member(path, {".txt", ".tsv"}) if kind in SHARED_EXPORTS else nullcontext(path)
    with context as member:
        if member is None:
            raise ValueError("Expected a safe supplier table")
        with TextIOWrapper(member.open("rb"), encoding="utf-8-sig", newline="") as stream:
            headers = table.recognized_columns(stream)
            if not headers:
                raise ValueError("The supplier table headers changed")
            columns = {name: idx for idx, name in enumerate(headers)}
            number = 1
            while line := stream.readline(table.MAX_ROW_CHARS + 1):
                number += 1
                cells = table.split_row(line)
                if any(cells):
                    yield number, line, cells, headers, columns


def table_candidates(path, kind, archives, table, hints):
    hint_names = tuple(f"ClassificationLevel{depth}" for depth in range(1, 5))
    product_names = ("SupplierArticleNumber", "ArticleID", "OwnArticleNumber")
    for number, _, cells, headers, columns in table_stream(path, kind, archives, table):
        location = f"row:{number}"
        if len(cells) != len(headers):
            yield location, location, "", "", "", "und", None, None
            continue
        group = cells[columns["ArticleGroupID"]] or location
        parts = [cells[columns[name]].strip() for name in product_names if name in columns]
        product_id = next((part for part in parts if part), "")
        supplier = cells[columns["SupplierGLN"]].strip() if "SupplierGLN" in columns else ""
        caption = next((cells[columns[name]] for name in ("ArticleName", "Description")
                        if name in columns and cells[columns[name]].strip()), "")
        labels = tuple(normalize_label(cells[columns[name]]) for name in hint_names if name in columns)
        yield group, location, product_id, supplier, caption, "nl" if kind in SHARED_EXPORTS else "und", hints.get(labels), None


def previous_reviews():
    files = {}
    blocked = defaultdict(lambda: (set(), set()))
    for path in sorted((TASK / "experiments/candidates/native").glob("*.json")):
        data = read_json(path)
        if not isinstance(data, dict) or not isinstance(data.get("records"), dict) or not data.get("source_name"):
            continue
        files[path.relative_to(TASK).as_posix()] = digest(path)
        hashes, locators = blocked[data["source_name"]]
        locators.update(data["records"])
        hashes.update(row["group_sha256"] for row in data["records"].values() if row.get("group_sha256"))
    return blocked, files


def stratified_order(buckets, seed):
    """Interleave strata with weights proportional to the square root of available groups."""
    ordered = []
    for stratum, pool in buckets.items():
        key = "\0".join(stratum)
        weight = max(1, isqrt(len(pool)))
        pool.sort(key=lambda row: stable_hash(seed, row.source, row.group))
        tie = stable_hash(seed, key)
        ordered.extend((index / weight, tie, row) for index, row in enumerate(pool))
    ordered.sort(key=lambda item: item[:2])
    return [row for _, _, row in ordered]


def balanced_sources(buckets, seed):
    by_source = defaultdict(dict)
    for stratum, rows in buckets.items():
        if rows:
            by_source[stratum[0]][stratum] = rows
    positions = []
    for source, strata in by_source.items():
        ordered = stratified_order(strata, seed)
        weight = max(1, isqrt(len(ordered)))
        tie = stable_hash(seed, source)
        positions.extend((offset / weight, tie, row) for offset, row in enumerate(ordered))
    positions.sort(key=lambda item: item[:2])
    return [row for _, _, row in positions]


def partition(components, seed, train, evaluation, phrases):
    buckets = defaultdict(list)
    for row in components:
        branch = row.hint.split("/", 1)[0] if row.hint else category(row.caption, phrases)
        buckets[row.source, row.supplier, row.language, branch].append(row)
    reserve = min(max(1000, (train + evaluation) // 20),
                  (sum(map(len, buckets.values())) - train - evaluation) // 2)
    if reserve < 0:
        raise ValueError("The disjoint source inventory cannot fill both requested pools")
    source_counts = Counter()
    for stratum, rows in buckets.items():
        source_counts[stratum[0]] += len(rows)
    retained = Counter()
    heldout = []
    for row in balanced_sources(buckets, seed + ":evaluation"):
        cap = max(1, source_counts[row.source] // 5)
        if retained[row.source] >= cap:
            continue
        heldout.append(row)
        retained[row.source] += 1
        if len(heldout) == evaluation + reserve:
            break
    frozen = {(row.source, row.group) for row in heldout}
    available = {key: [row for row in rows if (row.source, row.group) not in frozen] for key, rows in buckets.items()}
    picked = balanced_sources(available, seed + ":train")[:train + reserve]
    return {"training_pool": picked, "evaluation_holdout": heldout}


def freeze_distinct_evidence(splits, train, evaluation, prior=()):
    """Exclude duplicate normalized descriptions from the finalized pools."""
    evidence = set(prior)
    frozen, omitted = {}, {}
    for split, count in (("evaluation_holdout", evaluation), ("training_pool", train)):
        chosen = frozen[split] = []
        omitted[split] = 0
        for row in splits[split]:
            fingerprint = evidence_key(row.product.evidence)
            if fingerprint in evidence:
                omitted[split] += 1
                continue
            evidence.add(fingerprint)
            chosen.append(row)
            if len(chosen) == count:
                break
        if len(chosen) != count:
            raise ValueError("The reserve is too small to fill the pools after exact evidence matching")
    return frozen, omitted


def write_pool(path, rows, split, phrases):
    sources, suppliers, languages, categories = (Counter() for _ in range(4))
    payload = sha256()
    with path.open("xb") as raw:
        path.chmod(0o600)
        with gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0, compresslevel=3) as output:
            for row in rows:
                branch = row.hint.split("/", 1)[0] if row.hint else category(row.caption, phrases)
                sources[row.source] += 1
                if row.product.supplier_id:
                    suppliers[stable_hash("supplier", row.product.supplier_id).hex()] += 1
                languages[row.product.language] += 1
                categories[branch] += 1
                record = {"source_file": row.source, "group_key": stable_hash(row.source, row.group).hex(),
                          "label_status": "unreviewed", "article": asdict(row.product)}
                if split == "training_pool":
                    record["unverified_supplier_hint"] = row.hint
                line = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                payload.update(line)
                output.write(line)
    return {"groups": len(rows), "path": path.name, "sha256": digest(path), "payload_sha256": payload.hexdigest(),
            "sources": dict(sources), "suppliers_with_ids": len(suppliers), "languages": dict(languages),
            "category_hint_branches": dict(categories), "verified_labels": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, required=True)
    parser.add_argument("--evaluation", type=int, required=True)
    parser.add_argument("--seed", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--bundle", help="Use the originally recorded release when reproducing a draw.")
    parser.add_argument("--exclude-pool", action="append", default=[],
                        help="Exclude both splits from a previously published pool version.")
    args = parser.parse_args()
    version = identifier(args.version)
    if min(args.train, args.evaluation) <= 0:
        parser.error("Both requested group counts must be positive")
    state = read_json(TASK / "TASK_STATE.json")
    receipt_path = TASK / "experiments/sessions/teacher-retraining-20261122-start.json"
    profile = read_json(receipt_path)["source_profile"]
    input_dir = TASK / "input/DirtyInputData"
    current = {p.name for p in input_dir.iterdir() if p.is_file() and not p.name.startswith(".")}
    if current != profile.keys():
        raise ValueError("The DirtyInput inventory differs from the recorded source profile")
    if any(p.is_file() and not p.name.startswith(".") for directory in (
        TASK / "input/GoldenInputData", TASK / "datasets/checkdata/golden"
    ) for p in directory.rglob("*")):
        raise ValueError("Register and exclude the existing independently protected golden product identities before drawing")
    release = identifier(args.bundle or state["recommended_experimental_candidate"])
    bundle = ROOT / ".artifacts/releases/product-classification" / release
    manifest = verify(bundle)
    package = "dirty_pool_runtime"
    reader(bundle, package)
    modules = [import_module(f"{package}.{name}") for name in
               ("supplier_archive", "supplier_adapters", "legacy_supplier", "tabular_supplier")]
    archives, _, _, table = modules
    product_type = import_module(f"{package}.ingest").Product
    catalog = import_module(f"{package}.catalog").Catalog(bundle / manifest["catalog"]["path"])
    phrases, hints = category_index(catalog), catalog_hints(catalog, "nl-NL")
    cache_path = TASK / "experiments/artifacts/normalized-source-cache-v1.json"
    caches = read_json(cache_path)["artifacts"]
    old, old_files = previous_reviews()
    prior_groups, prior_locators, prior_ids, prior_evidence, prior_files = previous_pools(args.exclude_pool)
    previously_selected = set()
    protected_shared = set().union(*(hashes for name, (hashes, _) in old.items()
                                    if profile.get(name, {}).get("format") in SHARED_EXPORTS))
    groups, by_source, scan = Groups(), {}, {}
    destination = STORAGE / version
    if destination.exists():
        raise FileExistsError(destination)
    for source, descriptor in profile.items():
        path, kind = input_dir / source, descriptor["format"]
        if digest(path) != descriptor["sha256"]:
            raise ValueError(f"DirtyInput changed: {source}")
        bucket = by_source[source] = {}
        blocked_hashes, blocked_locations = old[source]
        print(f"Reading {source} ({descriptor['articles']:,} articles)", flush=True)
        cached = caches.get(source)
        if kind in {"TSV", "ZIP-supplier-TSV"}:
            records = table_candidates(path, kind, archives, table, hints)
        else:
            parsed = (stream_cache(cached, source, descriptor["sha256"], cached["parser_manifest_sha256"], product_type)
                      if cached else source_records(path, kind, modules))
            records = ((group, p.location, p.product_id or "", p.supplier_id or "", title(p),
                        p.language, None, p) for group, p in parsed)
        count = 0
        for group, location, product_id, supplier, caption, language, hint, product in records:
            count += 1
            if group not in bucket:
                index = bucket[group] = groups.add()
                fingerprint = sha256(group.encode()).hexdigest()
                if fingerprint in blocked_hashes or (kind in SHARED_EXPORTS and fingerprint in protected_shared):
                    groups.blocked.add(index)
                if prior_groups and stable_hash(source, group) in prior_groups:
                    previously_selected.add(index)
                if kind in SHARED_EXPORTS and not FALLBACK.fullmatch(group):
                    groups.connect(index, stable_hash("export-group", group))
            index = bucket[group]
            if location in blocked_locations:
                groups.blocked.add(index)
            if (source, location) in prior_locators:
                previously_selected.add(index)
            if not product_id:
                continue
            if supplier:
                alias = stable_hash("supplier-item", supplier.casefold(), product_id.casefold())
                groups.connect(index, alias)
                if alias in prior_ids:
                    previously_selected.add(index)
            if product and product.evidence and HAS_NUMBER.search(product.evidence):
                groups.connect(index, stable_hash("evidence", product.evidence.casefold()))
                if prior_evidence and evidence_key(product.evidence) in prior_evidence:
                    previously_selected.add(index)
            if not caption and not (product and product.evidence):
                continue
            if groups.rows[index] is None:
                groups.rows[index] = Representative(source, group, location, supplier, language, caption, hint, product)
            if count % 100000 == 0:
                print(f"  {count:,} article rows inventoried", flush=True)
        if (count, len(bucket)) != (descriptor["articles"], descriptor["groups"]):
            raise ValueError(f"Source inventory differs from the audited counts for {source}: {(count, len(bucket))}")
        scan[source] = {"articles": count, "groups": len(bucket), "format": kind, "sha256": descriptor["sha256"],
                        "cached_parser_sha256": cached["parser_manifest_sha256"] if cached else None}

    print("Selecting group-disjoint evaluation and training pools", flush=True)
    reviewed = {groups.root(index) for index in groups.blocked}
    prior = {groups.root(index) for index in previously_selected}
    excluded = reviewed | prior
    reps = {}
    for index, row in enumerate(groups.rows):
        if row is None or (root := groups.root(index)) in excluded:
            continue
        rank = (profile[row.source]["groups"], stable_hash(args.seed, row.source, row.group))
        if root not in reps or rank < reps[root][0]:
            reps[root] = (rank, row)
    eligible_sources = Counter(row.source for _, row in reps.values())
    splits = partition((row for _, row in reps.values()), args.seed, args.train, args.evaluation, phrases)
    selection = {row.source: {} for rows in splits.values() for row in rows if row.product is None}
    for rows in splits.values():
        for row in rows:
            if row.product is None:
                selection[row.source][int(row.location.split(":", 1)[1])] = row
    for name, locations in selection.items():
        print(f"Normalizing {len(locations):,} chosen article rows from {name}", flush=True)
        for number, line, _, headers, _ in table_stream(input_dir / name, profile[name]["format"], archives, table):
            if (row := locations.pop(number, None)) is not None:
                item, = table.stream_records(StringIO(line), headers, name)
                if item.product.reason or not item.product.evidence:
                    raise ValueError("A selected article has unusable normalized evidence")
                row.product = replace(item.product, location=row.location)
            if not locations:
                break
        if locations:
            raise ValueError("Some selected article locators were not found")
    splits, duplicates = freeze_distinct_evidence(splits, args.train, args.evaluation, prior_evidence)

    STORAGE.mkdir(parents=True, mode=0o700, exist_ok=True)
    with TemporaryDirectory(dir=STORAGE) as temporary:
        draft = Path(temporary) / version
        draft.mkdir(mode=0o700)
        details = {name: write_pool(draft / f"{name}.jsonl.gz", rows, name, phrases) for name, rows in splits.items()}
        report = {"id": version, "status": "drawn_unreviewed", "seed": args.seed,
                  "catalog_version": catalog.version, "runtime_release": release,
                  "runtime_manifest_sha256": digest(bundle / "manifest.json"),
                  "source_profile_sha256": digest(receipt_path), "source_inventory": scan,
                  "prior_review_fingerprints": old_files, "source_group_components_available": len(reps),
                  "prior_review_components_excluded": len(reviewed), "pools": details,
                  "excluded_pool_manifest_fingerprints": prior_files,
                  "prior_pool_components_excluded": len(prior),
                  "eligible_representatives_by_source": dict(eligible_sources),
                  "materialized_exact_descriptions_excluded": duplicates,
                  "method": "One article per linked component. Draw evaluation first, then training. "
                            "Balance sources using square-root weights, then balance supplier, language proxy and "
                            "catalog branch hints within each source. Limit each source's evaluation draw to 20% "
                            "of its eligible representatives, with a minimum cap of one.",
                  "identity_policy": "Shared export group IDs, supplier product IDs and identical informative evidence "
                                     "where available. All identical normalized descriptions are removed after "
                                     "materialization. Unknown or fuzzy near-duplicates require review before scoring.",
                  "label_policy": "All selected records are unreviewed. Supplier hints are provisional sampling metadata.",
                  "storage": destination.relative_to(ROOT).as_posix()}
        write_json(draft / "manifest.json", report)
        draft.rename(destination)
    print(json.dumps({name: {"groups": data["groups"], "sources": data["sources"]}
                      for name, data in details.items()}), flush=True)


if __name__ == "__main__":
    main()
