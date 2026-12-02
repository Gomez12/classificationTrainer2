"""Collect the exact GS1 runtime's semantic shortlist and verifier scores."""

import argparse
import json
from pathlib import Path
import sys

from semantic import ABSTAIN, ASSETS, TASK, digest, read_tsv

sys.path.insert(0, str(TASK / "deliverables/agenttrained/runtime"))
from infer import Engine, ProductText


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = (TASK / args.output).resolve()
    if not output.is_relative_to(ASSETS / "sessions"):
        raise ValueError("Write scores under task sessions")
    cases = read_tsv(args.panel)
    if not cases or any(row["review"] != "teacher_reviewed" for row in cases):
        raise ValueError("Use a reviewed supplier panel")
    manifest = TASK / args.manifest
    config = json.loads(manifest.read_text())
    if not config.get("rerank"):
        raise ValueError("The runtime manifest must enable verification")
    engine = Engine(config, with_enrichment=False, requirements_profile=None)
    scored = []
    with engine.torch.inference_mode():
        for row in cases:
            evidence = ProductText.clean(row["evidence"])
            if not evidence:
                raise ValueError(f"Empty evidence: {row['source_group']}")
            menu, cosine = engine.shortlist(evidence, config["depth"])
            verifier_menu = [*menu, ABSTAIN]
            scores = engine.verify_menu(evidence, verifier_menu)
            selected = engine.choose_brick(verifier_menu, cosine, scores.clone())
            scored.append({**row, "menu": menu, "similarities": cosine.tolist(),
                           "verifier_scores": scores.tolist(), "runtime_prediction": selected})
    receipt = {"n": len(scored), "correct": sum(row["runtime_prediction"] == row["brick"] for row in scored),
               "manifest_sha256": digest(manifest), "panel_sha256": digest(TASK / args.panel),
               "rows": scored}
    output.write_text(json.dumps(receipt, indent=2) + "\n")
    print({key: value for key, value in receipt.items() if key != "rows"})


if __name__ == "__main__":
    main()
