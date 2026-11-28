"""Compare exact supplier identities and title fields across export editions."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_compare_supplier_downloads import captions, workbook_groups
from hill_model import assert_inputs
from hill_reviewed_pdf_products import fold
from teacher import FOLDER, RELEASE, update_current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    if config.get("xls_wheel"):
        sys.path.insert(0, str(ROOT / config["xls_wheel"]))
    from tasks.ezbaseclassification.deliverables.agenttrained.runtime.downloaded_supplier import records_for

    sources, records = {}, {}
    for name, file in config["sources"].items():
        metadata = {}
        groups, counts = workbook_groups(ROOT / file, records_for, metadata)
        sources[name] = {"source": file, "sha256": config["inputs"][file], "metadata": metadata, "counts": counts}
        records[name] = groups
    anchor = config["reference"]
    supplier = sources[anchor]["metadata"].get("supplier")
    if fold(supplier or "") != fold(config["supplier"]):
        raise ValueError("The BMEcat anchor identifies a different supplier")
    canonical = records[anchor]
    results, cases = {}, []
    for name, groups in records.items():
        if name == anchor:
            continue
        metrics = Counter()
        shared = groups.keys() & canonical.keys()
        for identity in sorted(shared):
            if len(groups[identity]) != 1 or len(canonical[identity]) != 1:
                metrics["repeated identity unresolved"] += 1
                continue
            received, = groups[identity]
            reference, = canonical[identity]
            left = tuple(map(fold, captions(received.evidence)))
            right = tuple(map(fold, captions(reference.evidence)))
            if left and right:
                agreement = "matching named title" if left == right else "different named title"
            else:
                agreement = "title missing"
            metrics[agreement] += 1
            cases.append({"source": name, "product_id": identity, "source_location": received.location,
                          "reference_location": reference.location, "source_evidence": received.evidence,
                          "reference_evidence": reference.evidence, "title_agreement": agreement})
        results[name] = {"exact_ids_in_both": len(shared), "only_in_source": len(groups.keys() - canonical.keys()),
                         "only_in_reference": len(canonical.keys() - groups.keys()), "title_agreement": metrics}
    joined = set(canonical)
    for groups in records.values():
        joined.intersection_update(groups)
    output = FOLDER / f"{config['id']}.json"
    table = persist(FOLDER / f"{config['id']}-exact-identity-matches.jsonl.gz", cases)
    result = {"supplier": supplier, "reference": config["reference"], "sources": sources, "matches": results,
              "ids_present_in_every_source": len(joined), "matched_records": table,
              "training_eligible": False, "seconds": monotonic() - started}
    for source in sources.values():
        for key, value in source["metadata"].items():
            if isinstance(value, set):
                source["metadata"][key] = sorted(value)
    write_json(output, result)
    update_current(phase=f"Compared {len(cases):,} matched records across supplied formats for {supplier}",
                   hill_metrics={"article IDs shared by all editions": len(joined), "matched records": len(cases)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
