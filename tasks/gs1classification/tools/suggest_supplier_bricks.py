"""Suggest GPC bricks for a bounded, deterministically sampled supplier review batch."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from semantic import ABSTAIN, ASSETS, TASK, digest, read_tsv

sys.path.insert(0, str(TASK / "deliverables/agenttrained/runtime"))
from infer import Engine, ProductText


def select_rows(config):
    reviewed = [row for path in config["exclude_panels"] for row in read_tsv(path)]
    groups = {row["source_group"] for row in reviewed if row.get("source_group")}
    products = {(row.get("supplier_id"), row.get("product_id")) for row in reviewed}
    gtins = {row["gtin"].lstrip("0") for row in reviewed if row.get("gtin")}
    sources = Counter()
    selected = []
    with (TASK / config["queue"]).open() as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            source = row["source"].split("!")[0]
            if (row["source_group"] in groups
                    or (row["supplier_id"], row["product_id"]) in products
                    or (row.get("gtin") or "").lstrip("0") in gtins
                    or sources[source] >= config["per_source"]):
                continue
            evidence = ProductText.clean(row["evidence"])
            if not evidence:
                continue
            selected.append({**row, "queue_index": index, "evidence": evidence})
            sources[source] += 1
            if len(selected) == config["limit"]:
                break
    return selected, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output = (TASK / args.output).resolve()
    if not output.is_relative_to(ASSETS / "sessions"):
        raise ValueError("Write suggestion batches under task sessions")
    rows, sources = select_rows(config)
    manifest = TASK / config["manifest"]
    settings = json.loads(manifest.read_text())
    engine = Engine(settings, with_enrichment=False, requirements_profile=None)
    results = []
    with engine.torch.inference_mode():
        for row in rows:
            evidence = row["evidence"]
            menu, cosine = engine.shortlist(evidence, settings["depth"])
            verifier_menu = [*menu, ABSTAIN]
            scores = engine.verify_menu(evidence, verifier_menu)
            prediction = engine.choose_brick(verifier_menu, cosine, scores)
            ranking = scores.topk(2)
            results.append({**row, "suggestion": prediction, "retrieval_first": menu[0],
                            "runner_up": verifier_menu[int(ranking.indices[1])],
                            "margin": float(ranking.values[0] - ranking.values[1])})
    receipt = {"cases": len(results), "sources": dict(sources), "config_sha256": digest(args.config),
               "manifest_sha256": digest(manifest), "queue_sha256": digest(TASK / config["queue"]),
               "suggestions": results}
    output.write_text(json.dumps(receipt, indent=2) + "\n")
    print({key: value for key, value in receipt.items() if key != "suggestions"})


if __name__ == "__main__":
    main()
