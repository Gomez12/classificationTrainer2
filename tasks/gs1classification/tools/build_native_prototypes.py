"""Fit GPC catalog prototypes using group-balanced supplier representations."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from time import monotonic

from semantic import ABSTAIN, ASSETS, TASK, digest, read_tsv
from semantic_retrieval import normalize, query_vectors

sys.path.insert(0, str(TASK / "deliverables/agenttrained/runtime"))
from infer import Engine, ProductText


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output = (TASK / args.output).resolve()
    if not output.is_relative_to(ASSETS / "sessions"):
        raise ValueError("Write prototypes under task sessions")
    rows = read_tsv(config["training"])
    if len({row["source_group"] for row in rows}) != len(rows):
        raise ValueError("Use exactly one article per training product group")
    if any(row["review"] != "teacher_reviewed" for row in rows):
        raise ValueError("Prototype fitting requires reviewed supplier evidence")
    manifest = TASK / config["incumbent"]
    settings = json.loads(manifest.read_text())
    device = config.get("device", "cuda")
    started = monotonic()
    engine = Engine(settings, with_enrichment=False, requirements_profile=None, device=device)
    torch = engine.torch
    groups = defaultdict(list)
    engine.tok.padding_side = "right"
    engine.verifier.set_adapter("query")
    with torch.inference_mode():
        for row in rows:
            if row["brick"] == ABSTAIN:
                continue
            evidence = ProductText.clean(row["evidence"])
            vector = query_vectors(torch, engine.tok, engine.query, [evidence],
                                   engine.center, settings["use_views"])[0]
            groups[row["brick"]].append((row["supplier_id"], vector))
        index = engine.index.clone()
        positions = {code: ix for ix, code in enumerate(engine.codes)}
        supports = {}
        weight = config["prototype_weight"]
        minimum_suppliers = config.get("minimum_suppliers", 1)
        supplier_balanced = config.get("supplier_balanced", False)
        for code, examples in groups.items():
            if len(examples) < config["minimum_groups"]:
                continue
            if supplier_balanced:
                suppliers = defaultdict(list)
                for supplier, vector in examples:
                    if supplier:
                        suppliers[supplier].append(vector)
                if len(suppliers) < minimum_suppliers:
                    continue
                vectors = [torch.stack(batch).mean(dim=0) for batch in suppliers.values()]
            else:
                vectors = [vector for _, vector in examples]
            position = positions[code]
            learned = normalize(torch, torch.stack(vectors).mean(dim=0))
            index[position] = normalize(torch, (1 - weight) * index[position] + weight * learned)
            supports[code] = len(examples)
    if not supports:
        raise ValueError("No brick has enough independent product groups")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "catalog-prototypes.pt"
    torch.save({"codes": engine.codes, "normalized_vectors": index.cpu(),
                "center": engine.center.cpu()}, path)
    receipt = {"training_sha256": digest(TASK / config["training"]), "manifest_sha256": digest(manifest),
               "artifact_sha256": digest(path), "groups": len(rows), "bricks": len(supports),
               "supports": supports, "prototype_weight": weight,
               "supplier_balanced": supplier_balanced, "minimum_suppliers": minimum_suppliers,
               "device": device, "seconds": monotonic() - started}
    (output / "prototype-fit.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt)


if __name__ == "__main__":
    main()
