"""Check the proposed continuous-title reader before changing the active preview."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_model import assert_inputs, bounded_stop
from tasks.ezbaseclassification.deliverables.Cliscript.classify import iter_file_products, load_reference
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.datanorm_text import has_continuous_title, title_fields
from teacher import FOLDER, PROGRESS, update_current

from runtime.ingest import normalized


def compare_file(path, stop, reconstruct=title_fields):
    before = {product.location: product for product in iter_file_products(path, ".001")}
    candidate, counts = {}, Counter()
    seen = set()
    with path.open("r", encoding="cp850", newline="") as stream:
        preamble = stream.readline(65536)
        if not has_continuous_title(preamble):
            raise ValueError("The source preamble does not identify the verified ABB layout")
        for ordinal, line in enumerate(stream, 2):
            if monotonic() >= stop:
                raise TimeoutError("The ABB text reconstruction exceeded its bound")
            if not line.startswith(("A;N;", "A;A;")):
                continue
            columns = line.rstrip("\r\n").split(";")
            location = f"datanorm:{ordinal}"
            previous = before[location]
            first, second = columns[4:6]
            original = {"ProductId": columns[2], "Language": "de", "Name": first, "Description": second}
            if normalized(original, path.name, location) != previous:
                raise ValueError("The current DATANORM reader differs from the registered source proof")
            name, description = reconstruct(first, second, continuous=True)
            rebuilt = normalized({**original, "Name": name, "Description": description}, path.name, location)
            if (rebuilt.product_id, rebuilt.supplier_id, rebuilt.location, rebuilt.source, rebuilt.language, rebuilt.reason) != (
                    previous.product_id, previous.supplier_id, previous.location, previous.source, previous.language, previous.reason):
                raise ValueError("The proposed text reconstruction changed source metadata")
            if name + description != first + second:
                raise ValueError("The proposed join did not preserve the original title characters")
            if rebuilt.product_id in seen:
                raise ValueError("The two-format trial requires distinct raw order numbers")
            candidate[rebuilt.product_id] = rebuilt
            seen.add(rebuilt.product_id)
            counts.update({"records": 1, "joined": rebuilt.evidence != previous.evidence,
                           "alphabetic_boundary_rejoined": bool(name != first and first[-1].isalpha() and second[0].isalpha())})
    if len(candidate) != len(before):
        raise ValueError("The source record count changed with the proposed text reconstruction")
    return candidate, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=25)
    catalog = load_reference("cpu")[2]
    editions, scopes = {}, {}
    for name, location in config["sources"].items():
        editions[name], scopes[name] = compare_file(ROOT / location, stop)
    first, second = editions.values()
    if first.keys() != second.keys():
        raise ValueError("The reconstructed editions have different source article identities")
    identical = sum(first[sku].evidence == second[sku].evidence for sku in first)
    proposed = []
    for item in rows(config["pilot"]):
        repaired = first[item["product_id"]]
        proposed.append({**item, "reconstructed_datanorm": vars(repaired)})
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"catalog": catalog.version, "sources": scopes, "paired_article_groups": len(first),
                        "identical_reconstructed_evidence": identical,
                        "pilot": persist(output.with_suffix(".jsonl.gz"), proposed),
                        "training_eligible": False, "new_model_forwards": 0, "seconds": monotonic() - started})
    update_current(phase="Verified lossless text reconstruction across both original DATANORM editions",
                   hill_metrics={"matched source variants": len(first), "joined original titles": scopes["original"]["joined"]},
                   device="cpu", provenance={"path": output.relative_to(ROOT).as_posix(),"sha256": digest(output)})


if __name__ == "__main__":
    main()
