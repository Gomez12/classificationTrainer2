"""Load locally supplied products paired with predeclared Teacher references."""

from hashlib import sha256
from itertools import islice
from pathlib import Path

from dirty_adapters import records
from framework.methodology.state import ROOT, digest, read_json
from runtime.ingest import Product


def cached_source(review, descriptor):
    location = Path(descriptor["path"])
    path = (ROOT / location).resolve()
    if location.is_absolute() or not path.is_relative_to(ROOT / ".artifacts") or digest(path) != descriptor["sha256"]:
        raise ValueError("Native review snapshot differs from its registered local artifact")
    snapshot = read_json(path)
    if (snapshot["source"], snapshot["source_sha256"], snapshot["normalized_with_release"],
        snapshot["source_counts"]["articles"]) != (
        review["source_name"], review["source_sha256"], review["normalized_with_release"], review["source_records"]
    ):
        raise ValueError("Native review snapshot does not match the reviewed source and parser")
    articles = {}
    source_name = review["source_name"]
    archive = Path(source_name).suffix.casefold() == ".zip"
    # The frozen supplier table normalizes rows against the verified outer archive.
    flat_table_pool = (snapshot["source_counts"].get("format") == "ZIP-supplier-TSV"
                       and bool(snapshot.get("selection", {}).get("pools")))
    for row in snapshot["articles"]:
        candidate = Product(**row["normalized"])
        if candidate.location not in review["records"]:
            continue
        record = review["records"][candidate.location]
        same_source = (candidate.source == source_name and (not archive or flat_table_pool)
                       or archive and candidate.source.startswith(source_name + "!"))
        if (candidate.location in articles or not same_source
                or record["group_sha256"] != row["group_sha256"]
                or record["stratum"] != row["stratum"]
                or record["evidence_sha256"] != sha256(candidate.evidence.encode()).hexdigest()):
            raise ValueError("Native snapshot evidence or original locator changed")
        articles[candidate.location] = candidate
    if set(articles) != set(review["records"]):
        raise ValueError("Native review snapshot is missing original article locators")
    return articles


def read_review_manifest(task, descriptor):
    filename = descriptor["file"]
    if Path(filename).name != filename or Path(filename).suffix != ".json":
        raise ValueError("Invalid native review manifest filename")
    manifest = task / "experiments/candidates/native" / filename
    if digest(manifest) != descriptor["sha256"]:
        raise ValueError("Native Teacher review fingerprint changed")
    return read_json(manifest)


def read_native_review(task, descriptor, catalog, catalog_sha256, file_reader):
    review = read_review_manifest(task, descriptor)
    if review["catalog_version"] != catalog.version or review["catalog_sha256"] != catalog_sha256:
        raise ValueError("Native Teacher review belongs to a different catalog")
    source_name = review["source_name"]
    if Path(source_name).name != source_name:
        raise ValueError("Invalid source filename in the Teacher review")
    source = task / "input/DirtyInputData" / source_name
    if digest(source) != review["source_sha256"]:
        raise ValueError("Teacher review input changed")
    references = review["records"]
    source_records_expected = review.get("source_records", len(references))
    if source_records_expected < len(references):
        raise ValueError("Native review has more annotations than source records")
    for row in references.values():
        if (leaf := row["expected"]) and (leaf.count("/") != 3 or leaf not in catalog.nodes):
            raise ValueError("Provisional Teacher label falls outside the pinned catalog")

    def by_locator(products):
        count = 0
        index = {}
        for count, entry in enumerate(islice(products, source_records_expected + 1), 1):
            if entry.location in references:
                if entry.location in index:
                    raise ValueError("Native ingestion returned a repeated source locator")
                index[entry.location] = entry
        if count != source_records_expected or set(index) != set(references):
            raise ValueError("Native ingestion changed the number of articles or source locators")
        return index

    if descriptor := review.get("snapshot"):
        source_records = independent = cached_source(review, descriptor)
    elif review.get("normalized_with_release"):
        if file_reader is None:
            raise ValueError("This review requires the standalone reader")
        source_records = by_locator(file_reader(source, source.suffix.lower()))
        for key, article in source_records.items():
            if sha256(article.evidence.encode()).hexdigest() != references[key]["evidence_sha256"]:
                raise ValueError(f"Normalized reference evidence changed at {key}")
        independent = source_records
    else:
        source_records = by_locator(record.product for record in records(source, lambda _: None))
        independent = source_records if file_reader is None else by_locator(file_reader(source, source.suffix.lower()))
    for key, article in source_records.items():
        other = independent[key]
        if (article.product_id, article.supplier_id, article.evidence, article.language) != (
            other.product_id, other.supplier_id, other.evidence, other.language
        ):
            raise ValueError(f"Independent native parsing changed the input at {key}")
        if article.reason or not article.product_id:
            raise ValueError(f"Native article is missing a usable identifier at {key}")
    return review, source_records, independent


def registered_native_annotations(task):
    """Read classification records while validating metadata-only language overlays."""
    documents = {file.name: read_json(file) for file in (task / "experiments/candidates/native").glob("*.json")}
    for filename, document in documents.items():
        if isinstance(annotations := document.get("records"), dict):
            yield from annotations.values()
            continue
        source_name = document.get("source_review")
        source = documents.get(source_name, {}) if isinstance(source_name, str) else {}
        language_annotations = document.get("previously_und")
        if (set(document) != {"basis", "source_review", "reference_run", "previously_und"}
                or not isinstance(language_annotations, dict) or not isinstance(source.get("records"), dict)
                or not language_annotations.keys() <= source["records"].keys()):
            raise ValueError(f"Unrecognized native reference artifact: {filename}")
