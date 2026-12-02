"""Profile ETIM-backed product attributes without assigning EZ-base labels."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from defusedxml.ElementTree import iterparse

from framework.methodology.state import ROOT, digest, read_json, write_json
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.bmecat_etim_features import (
    EtimFeatureCatalog,
    children,
    etim_attributes,
    field,
)
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.downloaded_supplier import bmecat_record, name


ATTR_GROUP = ("PRODUCT_FEATURES", "ARTICLE_FEATURES")
REVIEW_LIMIT_PER_CODE = 3


def article_classes(article):
    return {field(node, "REFERENCE_FEATURE_GROUP_ID") for tag in ATTR_GROUP for node in children(article, tag)
            if field(node, "REFERENCE_FEATURE_SYSTEM_NAME").casefold().startswith(("etim ", "etim-"))
            and field(node, "REFERENCE_FEATURE_GROUP_ID")}


def profile(source, catalogs):
    counts, resolutions, attributed = Counter(), Counter(), {}
    attributions = {}
    path = ROOT / source["path"]
    stack = []
    metadata = {"supplier": source["supplier"], "languages": [source["language"]]}
    for event, element in iterparse(path, events=("start", "end"), forbid_entities=True, forbid_external=True):
        if event == "start":
            stack.append(element)
            continue
        if name(element) in {"PRODUCT", "ARTICLE"}:
            counts["articles"] += 1
            groups = article_classes(element)
            if groups:
                counts["with_declared_etim_class"] += 1
            attributes = etim_attributes(element, catalogs)
            if attributes:
                counts.update(articles_with_features=1, features=len(attributes))
                resolutions.update(attribute.label for attribute in attributes)
                if len(groups) == 1:
                    group = next(iter(groups))
                    prior = attributed.setdefault(group, [])
                    if len(prior) < REVIEW_LIMIT_PER_CODE:
                        article = bmecat_record(element, path, counts["articles"], metadata)
                        if article.product_id and article.evidence:
                            identity = sha256(f"{source['supplier']}|{article.product_id}".encode()).hexdigest()
                            if identity not in attributions:
                                prior.append(identity)
                                attributions[identity] = {
                                    "id": identity, "source": source["path"], "product_id": article.product_id,
                                    "source_class": group, "language": article.language, "native_evidence": article.evidence,
                                    "attributes": [asdict(item) for item in attributes],
                                }
            stack[-2].remove(element)
            element.clear()
            if counts["articles"] >= source["cap"]:
                break
        stack.pop()
    return {"counts": dict(counts), "frequent_properties": resolutions.most_common(20),
            "independent_source_codes_with_samples": len(attributed)}, list(attributions.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Input changed: {name}")
    started = perf_counter()
    catalogs = {int(key): EtimFeatureCatalog(ROOT / path, int(key)) for key, path in config["etim_sources"].items()}
    output = ROOT / config["directory"]
    cohorts, queue, total = {}, [], Counter()
    for source in config["sources"]:
        result, sample = profile(source, catalogs)
        cohorts[source["path"]] = result
        queue.extend(sample)
        total.update(result["counts"])
        print(source["supplier"], result["counts"], flush=True)
    queue_file = output / "private-technical-reading-list.json"
    write_json(queue_file, queue)
    write_json(output / "results.json", {"sources": cohorts, "totals": total, "example_records": len(queue),
        "reference_releases": sorted(catalogs), "feature_label_locale": "en",
        "seconds": perf_counter() - started, "queue_sha256": digest(queue_file),
        "scope": "Official source attributes only. ETIM labels do not supply EZ-base classifications."})


if __name__ == "__main__":
    main()
