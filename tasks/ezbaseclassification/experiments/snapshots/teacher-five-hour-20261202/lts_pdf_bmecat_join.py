"""Join PDF article identities to a same-supplier BMEcat archive."""
from collections import Counter
from pathlib import Path
from time import perf_counter

from framework.methodology.state import digest, read_json, write_json
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.downloaded_supplier import records_for

started = perf_counter()
session = Path("assets/sessions/teacher-five-hour-20261202")
out = session / "19-pdf-source-join"
archive = Path("assets/sessions/teacher-breadth-first-2h-20261202")
identities = next(archive.glob("*verify-pdf-article-identities-unlabeled-articles.json"))
source = Path("input/DirtyInputData/Download/LTS_BMEcat_9.0_2026-11-23_de.xml")
pdf_records = read_json(identities)
known = {row["product_id"]: row for row in pdf_records}
if len(known) != len(pdf_records):
    raise ValueError("Expected distinct PDF source identities")
profile = read_json(session / "intake.json")["files"][source.relative_to("input").as_posix()]
if digest(source) != profile["sha256"]:
    raise ValueError("The BMEcat source differs from the profiled export")
metadata = {}
matched, conflicts = {}, set()
counts = Counter()
for record in records_for(source, metadata):
    counts["xml_records"] += 1
    if not record.product_id or record.product_id not in known:
        continue
    counts["matching_xml_records"] += 1
    if record.reason or not record.evidence:
        counts["missing_evidence"] += 1
        continue
    if record.product_id in matched:
        if matched[record.product_id]["evidence"] != record.evidence:
            conflicts.add(record.product_id)
        continue
    matched[record.product_id] = {"pdf": known[record.product_id], "evidence": record.evidence,
                                 "language": record.language, "xml_locator": record.location}
linked = [row for key, row in matched.items() if key not in conflicts]
write_json(out / "private-linked-evidence.json", linked)
write_json(out / "results.json", {
    "pdf_identity_count": len(known), "counts": counts, "matched_unambiguous_groups": len(linked),
    "conflicting_xml_groups": len(conflicts), "languages": Counter(row["language"] for row in linked),
    "detailed": sum(len(row["evidence"]) > 100 for row in linked), "seconds": perf_counter() - started,
    "pdf_identity_sha256": digest(identities), "bme_source_sha256": profile["sha256"],
    "linked_evidence_sha256": digest(out / "private-linked-evidence.json"),
    "scope": "Same-supplier exact-ID linkage only. No EZ-base classification labels were assigned.",
})
