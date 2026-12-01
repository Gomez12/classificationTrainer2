"""Build and query Teacher-published LanceDB catalog generations."""

import fcntl
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from framework.methodology.state import ROOT, digest, identifier, read_json, write_json

TABLE = "classifications"
INDEX_FORMAT = 2
WORD = re.compile(r"[^\W_]+")


def index_columns(languages):
    return {language: language.lower().replace("-", "_") for language in languages}


def index_rows(snapshot):
    nodes = snapshot["nodes"]
    columns = index_columns(snapshot["languages"])
    for path in sorted(nodes):
        parts = path.split("/")
        if len(parts) != 4:
            continue
        parent = "/".join(parts[:3])
        row = {"path": path}
        for language, column in columns.items():
            leaf = nodes[path].get(language) or ""
            family = nodes[parent].get(language) or ""
            row[column] = leaf
            row[f"{column}_family"] = f"{leaf} {family}"
            row[f"{column}_grams"] = leaf
        yield row


def generation_metadata(snapshot_path, expected_sha256, lancedb_version):
    if digest(snapshot_path) != expected_sha256:
        raise ValueError(f"Catalog snapshot failed verification: {snapshot_path}")
    with gzip.open(snapshot_path, "rt", encoding="utf-8") as stream:
        snapshot = json.load(stream)
    version = identifier(snapshot["version"])
    data = list(index_rows(snapshot))
    identity = {"catalog_version": version, "snapshot_sha256": expected_sha256,
                "index_format": INDEX_FORMAT, "lancedb_version": lancedb_version}
    suffix = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return f"{version}-{suffix[:24]}", {**identity, "languages": snapshot["languages"], "leaves": len(data)}, data


class CatalogSearch:
    def __init__(self, path, catalog_version, snapshot_sha256):
        import lancedb

        self.metadata = read_json(path / "manifest.json")
        if (self.metadata["catalog_version"] != catalog_version
                or self.metadata["snapshot_sha256"] != snapshot_sha256
                or self.metadata["index_format"] not in (1, INDEX_FORMAT)
                or self.metadata["lancedb_version"] != lancedb.__version__):
            raise ValueError(f"LanceDB index differs from the verified catalog or index format: {path}")
        database = path / "db"
        if not (database / f"{TABLE}.lance").is_dir():
            raise ValueError(f"LanceDB table is missing: {path}")
        self.table = lancedb.connect(database).open_table(TABLE)
        columns = index_columns(self.metadata["languages"])
        self.columns = columns
        suffixes = ("", "_family", "_grams") if self.metadata["index_format"] == INDEX_FORMAT else ("", "_family")
        required = {column + suffix for column in columns.values() for suffix in suffixes}
        indexes = {column for item in self.table.list_indices() for column in item.columns}
        if not required <= indexes or self.table.count_rows() != self.metadata["leaves"]:
            raise ValueError(f"LanceDB generation is incomplete: {path}")

    def rank(self, text, language, limit, *, family=False, compounds=False):
        from lancedb.query import MatchQuery

        words = list(dict.fromkeys(word.casefold() for word in WORD.findall(text) if 1 < len(word) <= 40))[:48]
        if not words:
            return []
        codes = [code for code in self.columns if code.split("-")[0] == language.split("-")[0].lower()]
        rankings = []
        for code in codes or self.columns:
            column = self.columns[code]
            if family:
                column = f"{column}_family"
            elif compounds:
                if self.metadata["index_format"] != INDEX_FORMAT:
                    raise ValueError("Compound search requires the current catalog index format")
                column = f"{column}_grams"
            query = MatchQuery(" ".join(words), column=column)
            matches = self.table.search(query, query_type="fts").select(["path", "_score"]).limit(limit).to_list()
            rankings.append([match["path"] for match in matches])
        return rankings


def build_index(root, snapshot_path, expected_sha256):
    """Publish a complete immutable generation after checking the Teacher's snapshot."""
    import lancedb
    from lancedb.index import FTS

    name, expected, data = generation_metadata(snapshot_path, expected_sha256, lancedb.__version__)
    path = root / name
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        reused = path.exists()
        if not reused:
            with TemporaryDirectory(prefix=".build-", dir=root) as temporary:
                staging = Path(temporary) / name
                staging.mkdir()
                db = lancedb.connect(staging / "db")
                table = db.create_table(TABLE, data)
                for column in index_columns(expected["languages"]).values():
                    table.create_index(column, config=FTS(stem=False, remove_stop_words=False))
                    table.create_index(f"{column}_family", config=FTS(stem=False, remove_stop_words=False))
                    table.create_index(f"{column}_grams", config=FTS(base_tokenizer="ngram", ngram_min_length=3,
                                                                   ngram_max_length=4, stem=False,
                                                                   remove_stop_words=False))
                write_json(staging / "manifest.json", expected)
                verified = CatalogSearch(staging, expected["catalog_version"], expected_sha256)
                del verified, table, db
                staging.rename(path)
        existing = CatalogSearch(path, expected["catalog_version"], expected_sha256)
        if existing.metadata != expected:
            raise ValueError(f"LanceDB index manifest differs from the verified source: {path}")
    return {**expected, "path": path.relative_to(ROOT).as_posix(), "reused": reused}
