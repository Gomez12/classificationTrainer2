"""Exercise the pinned runtime reader through complete supplier exports."""

import argparse
from collections import Counter
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from teacher import FOLDER, INPUT, PROGRESS, RELEASE, update_current


@contextmanager
def compared_normalizers(counts):
    from hill_input_evidence import prioritized
    from runtime import ingest, legacy_supplier, supplier_adapters, tabular_supplier

    modules = (ingest, legacy_supplier, supplier_adapters, tabular_supplier)
    functions = [module.normalized for module in modules]
    original = ingest.normalized

    def capture(*args, **kwargs):
        baseline = original(*args, **kwargs)
        challenger = prioritized(*args, **kwargs)
        identity = lambda item: (item.source, item.location, item.product_id, item.supplier_id, item.reason)
        counts["same_traceability"] += identity(baseline) == identity(challenger)
        counts["identity_regressions"] += identity(baseline) != identity(challenger)
        counts["compared_records"] += 1
        counts["evidence_changed"] += baseline.evidence != challenger.evidence
        counts["language_changed"] += baseline.language != challenger.language
        counts["evidence_recovered_from_empty"] += not baseline.evidence and bool(challenger.evidence)
        counts["evidence_became_empty"] += bool(baseline.evidence) and not challenger.evidence
        return challenger

    try:
        for module in modules:
            module.normalized = capture
        yield
    finally:
        for module, original_function in zip(modules, functions):
            module.normalized = original_function


def audit_source(path, known, stop, emit, progress_every, compare):
    from runtime.supplier_input import iter_file_products

    started = monotonic()
    counters, locales, reasons, evidence_lengths = Counter(), Counter(), Counter(), Counter()
    comparisons = Counter()
    locations = set()
    terminal_digest = sha256()
    issues = []
    complete = True
    last_report = started

    def snapshot():
        return {"expected_source_articles": known["articles"], "expected_source_groups": known["groups"],
                "counts": dict(counters), "languages": dict(locales), "reasons": dict(reasons),
                "evidence_lengths": dict(evidence_lengths), "coordinate_identity_sha256": terminal_digest.hexdigest(),
                "issue_examples": issues, "seconds": round(monotonic() - started, 3), "source_sha256": known["sha256"],
                "paired_evidence_policy": comparisons}

    from contextlib import nullcontext
    comparison = compared_normalizers(comparisons) if compare else nullcontext()
    with comparison, closing(iter_file_products(path, path.suffix.casefold())) as products:
        for item in products:
            counters["emitted"] += 1
            counters["identified"] += bool(item.product_id)
            counters["empty_evidence"] += not bool(item.evidence)
            is_duplicate = item.location in locations
            counters["repeated_location"] += is_duplicate
            locations.add(item.location)
            locales[item.language] += 1
            length = len(item.evidence)
            evidence_lengths["missing" if not length else "1–79" if length < 80 else
                             "80–249" if length < 250 else "250–999" if length < 1000 else "1000+"] += 1
            identity = f"{item.location}\0{item.product_id or ''}\0{item.reason or ''}\n"
            terminal_digest.update(identity.encode())
            if item.reason or is_duplicate or not item.product_id:
                reason = item.reason or ("duplicate_source_location" if is_duplicate else "missing_product_id")
                reasons[reason] += 1
                if len(issues) < 15:
                    issues.append({"location": item.location, "reason": reason})
            if counters["emitted"] % 1024 == 0:
                at = monotonic()
                if at - last_report >= progress_every:
                    emit(snapshot())
                    last_report = at
                if at >= stop:
                    complete = False
                    break
    final = snapshot()
    final.update(exhausted_reader=complete,
                 count_delta=counters["emitted"] - known["articles"] if complete else None)
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    entry = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(entry, config, progress, reserve=40)
    sys.path.insert(0, str(RELEASE))
    completed = {}
    result_path = FOLDER / f"{config['id']}.json"
    for source in config["sources"]:
        if monotonic() >= stop:
            break
        known = progress["source_profile"][source]
        path = (INPUT / source).resolve()
        if not path.is_relative_to(INPUT) or digest(path) != known["sha256"]:
            raise ValueError(f"Supplier source changed before the measured audit: {source}")

        def show(current):
            found = sum(entry["counts"].get("identified", 0) for entry in completed.values())
            found += current["counts"]["identified"]
            phase = f"Reading {source}: {current['counts']['emitted']:,}/{known['articles']:,} articles"
            update_current(phase=phase, breadth_profile={"source articles with IDs": found,
                           "exhausted sources": sum(entry["exhausted_reader"] for entry in completed.values())},
                           current_source={"file": source, **current}, device="cpu")
            write_json(result_path, {"complete": completed, "active": {"file": source, **current}})

        update_current(phase=f"Streaming the full {source} export through the pinned runtime reader")
        measured = audit_source(path, known, stop, show, progress_every=20, compare=config["compare_evidence"])
        completed[source] = measured
        write_json(result_path, {"complete": completed, "active": None})
        if not measured["exhausted_reader"]:
            break
    summary = {
        "source articles emitted": sum(entry["counts"].get("emitted", 0) for entry in completed.values()),
        "source articles with IDs": sum(entry["counts"].get("identified", 0) for entry in completed.values()),
        "exhausted sources": sum(entry["exhausted_reader"] for entry in completed.values()),
        "exact source census matches": sum(entry["count_delta"] == 0 for entry in completed.values()),
        "source records flagged": sum(sum(entry["reasons"].values()) for entry in completed.values()),
        "paired input comparisons": sum(entry["paired_evidence_policy"]["compared_records"] for entry in completed.values()),
        "paired unchanged identities": sum(entry["paired_evidence_policy"]["same_traceability"] for entry in completed.values()),
        "paired evidence changes": sum(entry["paired_evidence_policy"]["evidence_changed"] for entry in completed.values()),
    }
    resource = {"seconds": round(monotonic() - entry, 3), "rss_bytes": getrusage(RUSAGE_SELF).ru_maxrss}
    write_json(result_path, {"sources": completed, "requested": config["sources"], "summary": summary,
                             "resource_usage": resource})
    update_current(phase="Preserved full-source reader counts and structured ingestion errors",
                   breadth_profile=summary, resource_usage=resource,
                   provenance={"path": result_path.relative_to(ROOT).as_posix(), "sha256": digest(result_path)},
                   device="cpu")


if __name__ == "__main__":
    main()
