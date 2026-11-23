"""Profile category evidence in the frozen DirtyInput group samples."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from breadth_inventory import profile_text
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import CaptionIndex, FORMATS, complete_small_sources, pool_records
from hill_model import assert_inputs
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(CATALOG)
    index = CaptionIndex(catalog)
    anchors = defaultdict(Counter)
    profiles = defaultdict(Counter)
    seen = set()
    started = last = monotonic()
    for stream in (pool_records(config, progress), complete_small_sources(config, progress)):
        for source, group, product in stream:
            if (source, group) in seen:
                raise ValueError(f"Duplicate sampled group in {source}")
            seen.add((source, group))
            counts = profiles[source]
            counts["groups"] += 1
            if product["reason"] or not product["product_id"]:
                counts["invalid"] += 1
                continue
            if match := index.match(product["evidence"]):
                leaf, matched_languages = match
                available = {language.partition("-")[0]: language for language in catalog.nodes[leaf]}
                declared = progress["source_profile"][source]["declared_language"].partition("-")[0]
                locale = available.get(product["language"].partition("-")[0]) or available.get(declared)
                if not locale and len(matched_languages) == 1:
                    locale = next(iter(matched_languages))
                if locale:
                    _, span = profile_text(product["evidence"])
                    anchors[source, leaf, locale][span] += 1
                    counts["anchored_groups"] += 1
            if monotonic() - last >= 12:
                last = monotonic()
                update_current(phase=f"Inspected {len(seen):,} sampled DirtyInput groups",
                               breadth_profile={"groups inspected": len(seen), "source and label anchors": len(anchors)})
    rows = [{"source": source, "leaf": leaf, "locale": locale,
             "format": FORMATS[progress["source_profile"][source]["format"]], "lengths": dict(lengths),
             "groups": sum(lengths.values())}
            for (source, leaf, locale), lengths in sorted(anchors.items())]
    path = FOLDER / "catalog-coverage-scope.json"
    leaves = {row["leaf"] for row in rows}
    write_json(path, {"id": config["id"], "groups": len(seen), "profiles": profiles, "anchors": rows,
                      "catalog_version": catalog.version, "input_fingerprints": progress["input_fingerprints"],
                      "seconds": monotonic() - started,
                      "method": "Aggregate category hints from product text. Supplier identities, text and labels are excluded."})
    update_current(breadth_profile={"groups inspected": len(seen), "suppliers inspected": len(profiles),
                                    "directly anchored leaves": len(leaves),
                                    "families with an anchor": len({leaf.rpartition("/")[0] for leaf in leaves})},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
