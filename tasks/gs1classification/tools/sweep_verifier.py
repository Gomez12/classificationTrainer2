"""Measure retrieval and verifier fusion on a fixed development panel."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import monotonic

from catalog import TASK, load_catalog
from semantic import ABSTAIN, digest, read_tsv, setup
from semantic_reranker import add_localized_titles, retrieve, scores_in_chunks


def main(config_path, output):
    config = json.loads(config_path.read_text())
    output = (TASK / output).resolve()
    if not output.is_relative_to(TASK / "assets/sessions"):
        raise ValueError("Run output must be within the task sessions directory")
    output.mkdir(parents=True, exist_ok=True)
    torch, tok, model = setup(config["revision"])
    catalog = load_catalog()
    if config["localized_titles"]:
        add_localized_titles(catalog)
    rows = read_tsv(config["development"])
    rows = retrieve(torch, tok, model, TASK / config["catalog_index"], rows,
                    config["depth"], config["use_views"])
    started = monotonic()
    model.eval()
    with torch.inference_mode():
        for row in rows:
            row["verifier_scores"] = scores_in_chunks(
                torch, tok, model, row["evidence"], [*row["menu"], ABSTAIN], catalog
            ).tolist()
    results = {}
    for depth in config["depths"]:
        for weight in config["weights"]:
            counts = Counter()
            for row in rows:
                prior = row["similarities"][:depth]
                average = sum(prior) / len(prior)
                scores = [value + weight * (sim - average) for value, sim in
                          zip(row["verifier_scores"], prior)]
                scores.append(row["verifier_scores"][-1])
                index = max(range(len(scores)), key=scores.__getitem__)
                prediction = [*row["menu"][:depth], ABSTAIN][index]
                counts["correct"] += prediction == row["brick"]
                counts["abstained"] += prediction == ABSTAIN
                counts["eligible_correct"] += prediction == row["brick"] != ABSTAIN
            results[f"{depth}:{weight}"] = dict(counts)
    payload = {"n": len(rows), "results": results, "rows": rows,
               "seconds": monotonic() - started,
               "dataset_sha256": digest(TASK / config["development"])}
    (output / "fusion.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({k: v for k, v in payload.items() if k != "rows"}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.config, args.output)
