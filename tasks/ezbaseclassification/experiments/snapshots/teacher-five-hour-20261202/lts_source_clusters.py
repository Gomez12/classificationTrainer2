"""Profile exact-ID-linked BMEcat rows by source category and article wording."""
from collections import Counter, defaultdict
from pathlib import Path
import re
from time import perf_counter

from defusedxml.ElementTree import iterparse
from framework.methodology.state import digest, read_json, write_json
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.downloaded_supplier import name, text

started = perf_counter()
session = Path("assets/sessions/teacher-five-hour-20261202")
join = session / "19-pdf-source-join"
out = session / "20-pdf-family-profile"
egress = join / "private-linked-evidence.json"
reference = read_json(join / "results.json")
if digest(egress) != reference["linked_evidence_sha256"]:
    raise ValueError("Joined evidence changed")
source = Path("input/DirtyInputData/Download/LTS_BMEcat_9.0_2026-11-23_de.xml")
if digest(source) != reference["bme_source_sha256"]:
    raise ValueError("BMEcat source differs from the join")
linked = {row["pdf"]["product_id"]: row for row in read_json(egress)}
clustered = defaultdict(list)
stack = []
for event, element in iterparse(source, events=("start", "end"), forbid_dtd=True):
    if event == "start":
        stack.append(element)
        continue
    if name(element) in {"ARTICLE", "PRODUCT"}:
        values = defaultdict(list)
        for field in element.iter():
            tag = name(field)
            if tag in {"SUPPLIER_AID", "SUPPLIER_PID", "REFERENCE_FEATURE_GROUP_ID", "DESCRIPTION_SHORT"}:
                values[tag].append(text(field))
        ids = values["SUPPLIER_AID"] + values["SUPPLIER_PID"]
        if ids and ids[0] in linked:
            labels = values["DESCRIPTION_SHORT"]
            item = linked.pop(ids[0])
            found = values["REFERENCE_FEATURE_GROUP_ID"]
            source_class = found[0] if len(found) == 1 else ""
            lead = re.split(r"\b\d", labels[0] if labels else "", maxsplit=1)[0].casefold()
            lead = " ".join(re.findall(r"[^\W\d_]+", lead))
            clustered[source_class, lead].append(item)
        if len(stack) > 1:
            stack[-2].remove(element)
        element.clear()
    stack.pop()
if linked:
    raise ValueError("Some linked identities disappeared")
counts = Counter()
shortlist = []
for (source_class, lead), items in sorted(clustered.items(), key=lambda pair: (-len(pair[1]), pair[0])):
    counts[source_class] += len(items)
    first = items[0]
    shortlist.append({"source_class": source_class, "title_stem": lead, "article_count": len(items),
                      "example": first, "pages": len({row["pdf"]["page"] for row in items})})
write_json(out / "private-reading-list.json", shortlist)
write_json(out / "results.json", {"linked_articles": counts.total(), "source_classes": counts,
    "candidate_source_clusters": len(clustered), "multirecord_clusters": sum(len(rows)>1 for rows in clustered.values()),
    "source_sha256": reference["bme_source_sha256"], "groups_sha256": digest(out / "private-reading-list.json"),
    "seconds": perf_counter() - started, "scope": "Source strata based on BMEcat feature-group IDs and title stems. Manual group and EZ-base label verification remains required."})
