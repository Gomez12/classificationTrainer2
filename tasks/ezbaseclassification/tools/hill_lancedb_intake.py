"""Verify publisher refresh, catalog isolation, and LanceDB index reuse."""

import argparse
from pathlib import Path
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from lancedb_catalog import CatalogSearch
from teacher import FOLDER, PROGRESS, STATE, index_catalogs, update_current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    refresh_path = ROOT / config["refresh"]
    publisher = read_json(refresh_path)
    if publisher["snapshot_sha256"] != read_json(PROGRESS)["catalog_refresh"]["snapshot_sha256"]:
        raise ValueError("Publisher refresh differs from session preparation")
    state = read_json(STATE)
    built = index_catalogs(state, refresh_path, publisher)
    reused = index_catalogs(state, refresh_path, publisher)
    probes = {}
    for role, descriptor in built.items():
        if reused[role] != {**descriptor, "reused": True}:
            raise ValueError("An unchanged snapshot did not reuse its generation")
        search = CatalogSearch(ROOT / descriptor["path"], descriptor["catalog_version"], descriptor["snapshot_sha256"])
        probes[role] = {language: search.rank(text, language, 3) for language, text in config["probes"].items()}
        if not all(any(rankings) for rankings in probes[role].values()):
            raise ValueError("A catalog index failed its search probes")
    if built["preview"]["path"] == built["publisher"]["path"]:
        raise ValueError("The two distinct input snapshots must have separate LanceDB generations")
    receipt = FOLDER / f"{config['id']}.json"
    result = {"generations": built, "reused": reused, "probes": probes, "seconds": monotonic() - started}
    write_json(receipt, result)
    update_current(phase="Verified separate reusable preview and publisher LanceDB indexes", device="cpu",
                   lancedb_catalogs=built, hill_metrics={"indexed preview leaves": built["preview"]["leaves"],
                                                         "indexed publisher leaves": built["publisher"]["leaves"]},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)})


if __name__ == "__main__":
    main()
