"""Read and write private, fingerprinted streams of normalized supplier articles."""

from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from framework.methodology.state import ROOT, digest


CACHE_ROOT = ROOT / ".artifacts/input-cache/product-classification"
VERSION = 1


@contextmanager
def draft_cache(source_sha256, parser_sha256):
    CACHE_ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    destination = CACHE_ROOT / f"v{VERSION}-{source_sha256}-{parser_sha256}.jsonl.gz"
    if destination.exists():
        raise FileExistsError(destination)
    with NamedTemporaryFile(dir=CACHE_ROOT, prefix=".normalized-", delete=False) as temporary:
        path = Path(temporary.name)
        try:
            with gzip.GzipFile(filename="", fileobj=temporary, mode="wb", compresslevel=1, mtime=0) as stream:
                yield stream, path, destination
        except BaseException:
            path.unlink(missing_ok=True)
            raise


def encode(group, product):
    return (json.dumps([group, product.source, product.location, product.product_id, product.supplier_id,
                        product.evidence, product.language, product.reason],
                       ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def stream_cache(descriptor, source_name, source_sha256, parser_sha256, product_type):
    path = (ROOT / descriptor["path"]).resolve()
    if (not path.is_relative_to(CACHE_ROOT.resolve()) or descriptor.get("version") != VERSION
            or descriptor["source_name"] != source_name or descriptor["source_sha256"] != source_sha256
            or descriptor["parser_manifest_sha256"] != parser_sha256 or digest(path) != descriptor["sha256"]):
        raise ValueError("Normalized source cache differs from the pinned input or parser")
    payload = sha256()
    count = 0
    with gzip.open(path, "rb") as stream:
        for line in stream:
            payload.update(line)
            group, source, location, product_id, supplier_id, evidence, language, reason = json.loads(line)
            yield group, product_type(source, location, product_id, supplier_id, evidence, language, reason)
            count += 1
    if count != descriptor["articles"] or payload.hexdigest() != descriptor["payload_sha256"]:
        raise ValueError("Normalized source cache record ledger does not match")
