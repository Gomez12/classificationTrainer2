"""Load locally supplied products paired with predeclared Teacher references."""

from hashlib import sha256
from itertools import islice
from pathlib import Path

from dirty_adapters import records
from framework.methodology.state import digest, read_json


def read_native_review(task, descriptor, catalog, catalog_sha256, file_reader):
    filename = descriptor["file"]
    if Path(filename).name != filename or Path(filename).suffix != ".json":
        raise ValueError("Invalid native review manifest filename")
    manifest = task / "experiments/candidates/native" / filename
    if digest(manifest) != descriptor["sha256"]:
        raise ValueError("Native Teacher review fingerprint changed")
    review = read_json(manifest)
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

    if review.get("normalized_with_release"):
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
