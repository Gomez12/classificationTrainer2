"""Build bounded, resumable slices of exact-leaf representations from the official catalog."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from time import monotonic

import numpy as np

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint
from hill_model import assert_inputs, bounded_stop, load_components
from hill_semantic_family_index import representations
from teacher import FOLDER, PROGRESS, RELEASE, update_current


def leaf_text(catalog, path, locale):
    _, section, family, caption = catalog.labels(path, locale)
    if not caption:
        raise ValueError(f"Missing caption for {path} in {locale}")
    context = family if family and family.casefold() != caption.casefold() else section
    return f"{caption}. {context}" if context else caption


def planned_leaves(catalog):
    return sorted(catalog.leaves, key=lambda path: sha256(path.encode()).digest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=37)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    snapshot = ROOT / config["current_catalog"]
    catalog = Catalog(snapshot)
    if catalog.version != progress["catalog_refresh"]["version"]:
        raise ValueError("The semantic index must use the reviewed current snapshot")
    adapter = config.get("adapter")
    folder = verify_checkpoint(adapter) if adapter else None
    if folder and read_json(folder / "training.json")["model_revision"] != progress["model"]["revision"]:
        raise ValueError("The retrieval adapter belongs to a different base revision")
    if config["locale"] not in catalog.languages:
        raise ValueError("The semantic index locale is unavailable")
    offset = config["start"]
    limit = config["count"]
    if offset < 0 or limit < 1:
        raise ValueError("A slice needs a valid positive extent")
    paths = planned_leaves(catalog)[offset:offset + limit]
    update_current(phase=f"Loading LFM3 to encode {len(paths):,} current level-four leaves", device="mps")
    _, _, model = load_components(progress, folder.as_posix() if folder else None)
    mids, ends = [], []
    completed = 0
    last_update = started
    for i in range(0, len(paths), config["batch_width"]):
        if monotonic() >= stop:
            break
        chunk = paths[i:i + config["batch_width"]]
        middle, final = representations(model, [leaf_text(catalog, path, config["locale"]) for path in chunk],
                                        middle_layer=config["middle_layer"], max_tokens=config["max_tokens"])
        mids.append(middle.astype(np.float16))
        ends.append(final.astype(np.float16))
        completed += len(chunk)
        if monotonic() - last_update >= 30:
            last_update = monotonic()
            update_current(phase=f"Encoded {completed:,} of {len(paths):,} current leaf captions",
                           hill_metrics={"represented level-four leaves": completed, "planned level-four leaves": len(paths)},
                           device=model.device)
    if not completed:
        raise TimeoutError("No eligible leaf representations could be saved")
    saved = paths[:completed]
    output = FOLDER / f"{config['id']}-vectors.npz"
    with output.open("xb") as stream:
        np.savez(stream, paths=np.asarray(saved), middle=np.concatenate(mids), final=np.concatenate(ends))
    receipt = FOLDER / f"{config['id']}.json"
    report = {"catalog": catalog.version, "catalog_sha256": digest(snapshot), "locale": config["locale"],
              "model_revision": progress["model"]["revision"], "adapter": adapter, "start": offset,
              "next_offset": offset + completed, "records": completed, "planned": len(paths),
              "complete": len(paths) == completed, "catalog_classes": len(catalog.leaves),
              "middle_layer": config["middle_layer"], "max_tokens": config["max_tokens"],
              "dimensions": mids[0].shape[1], "family_coverage": len({path.rsplit("/", 1)[0] for path in saved}),
              "branches": Counter(path.split("/", 1)[0] for path in saved),
              "text_definition": "Official item caption followed by its family or section context in the same locale.",
              "vectors": {"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)},
              "seconds": monotonic() - started, "device": model.device}
    write_json(receipt, report)
    update_current(phase=f"Saved {completed:,} current {config['locale']} level-four leaf vectors",
                   hill_metrics={"represented level-four leaves": completed, "represented families": report["family_coverage"]},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)}, device=model.device)


if __name__ == "__main__":
    main()
