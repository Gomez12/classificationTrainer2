"""Combine immutable locale indexes while preserving catalog and model provenance."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

import numpy as np

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from teacher import CATALOG, FOLDER, update_current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    first, *rest = [read_json(ROOT / path) for path in config["descriptors"]]
    keys = ("catalog_version", "catalog_sha256", "middle_layer", "feature_size", "definition", "max_tokens", "model_revision")
    fingerprint = {**{key: first[key] for key in keys}, "adapter": first.get("adapter")}
    if first["catalog_sha256"] != digest(CATALOG):
        raise ValueError("The encoded catalog no longer matches the protected snapshot")
    batches = {name: [] for name in ("paths", "locales", "middle", "final")}
    families = set()
    seen = set()
    for receipt in (first, *rest):
        if not receipt["complete"] or any(receipt.get(key) != value for key, value in fingerprint.items()):
            raise ValueError("Only complete and compatible family indexes may be joined")
        descriptor = receipt["vectors"]
        path = (ROOT / descriptor["path"]).resolve()
        if not path.is_relative_to(FOLDER) or digest(path) != descriptor["sha256"]:
            raise ValueError("A family index changed after it was frozen")
        with np.load(path, allow_pickle=False) as source:
            original = {name: source[name] for name in batches}
        identities = set(zip(original["paths"].tolist(), original["locales"].tolist(), strict=True))
        if len(identities) != receipt["records"] or identities & seen:
            raise ValueError("The input indexes have repeated or lost a language-family identity")
        seen |= identities
        families |= {family for family, language in identities}
        if any(original[name].shape != (receipt["records"], receipt["feature_size"])
               or not np.isfinite(original[name]).all() for name in ("middle", "final")):
            raise ValueError("A source vector archive has incompatible or invalid dimensions")
        for name, data in original.items():
            batches[name].append(data)
    counts = Counter(locale for _, locale in seen)
    if set(counts) != set(config["locales"]) or set(counts.values()) != {len(families)}:
        raise ValueError("The joined index does not cover every catalog family in all registered languages")
    vectors = FOLDER / f"{config['id']}-vectors.npz"
    with vectors.open("xb") as stream:
        np.savez(stream, **{name: np.concatenate(parts) for name, parts in batches.items()})
    receipt = FOLDER / f"{config['id']}.json"
    report = {**fingerprint, "vectors": {"path": vectors.relative_to(ROOT).as_posix(), "sha256": digest(vectors)},
              "records": len(seen), "target_records": len(seen), "distinct_families": len(families),
              "complete": True, "language_counts": counts, "source_receipts": config["descriptors"],
              "seconds": monotonic() - started}
    write_json(receipt, report)
    update_current(phase=f"Verified all {len(seen):,} family and language entries in the combined index",
                   hill_metrics={"families indexed": len(families), "catalog languages": len(counts)},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)}, device="cpu")


if __name__ == "__main__":
    main()
