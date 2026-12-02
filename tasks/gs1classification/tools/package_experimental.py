"""Write a reproducible manifest for the exploratory file-to-JSONL GS1 pipeline."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

from catalog import RELEASE, TASK
from semantic import digest, read_tsv

sys.path.insert(0, str(TASK / "assets/python/source-readers"))
sys.path.insert(0, str(TASK / "deliverables/agenttrained/runtime"))
from diy_profile import load_diy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", default="native")
    parser.add_argument("--reranker")
    parser.add_argument("--depth", type=int, default=24)
    parser.add_argument("--localized", action="store_true")
    args = parser.parse_args()
    session = Path("assets/sessions/gs1-hour-20261202")
    revision = "1da06bec6a819da10b54c67e5c90972b46d81871"
    attributes = defaultdict(set)
    for row in read_tsv("datasets/syntheticdata/attribute-curriculum-v1.tsv"):
        attributes[row["brick"]].add(row["attribute"])
    fields = load_diy()["fields"]
    config = {
        "version": "v0.1.0-exp.1", "status": "experimental",
        "model": "LiquidAI/LFM3-1.7B", "revision": revision,
        "model_snapshot": f"assets/models/lfm3-1.7b/{revision}",
        "model_origin": f"https://huggingface.co/LiquidAI/LFM3-1.7B/tree/{revision}",
        "model_license": "LFM Open License v1.0",
        "gpc_release": RELEASE, "use_views": True, "rerank": True,
        "depth": args.depth, "rerank_weight": 8.0, "localized_titles": args.localized,
        "catalog_index": (session / args.query / "catalog-vectors.pt").as_posix(),
        "query_adapter": (session / args.query / "adapter").as_posix(),
        "attribute_adapter": (session / "attributes/adapter").as_posix(),
        "quantity_adapter": (session / "measurements/adapter").as_posix(),
        "attributes": {key: sorted(values) for key, values in sorted(attributes.items())},
        "attribute_margin": 0.0, "quantity_margin": 0.0,
        "gpc_path": fields["0.024"]["technical_path"], "gpc_bms_id": fields["0.024"]["bms_id"],
        "market_path": fields["0.023"]["technical_path"],
        "runtime_versions": {"python": "3.12", "torch": "2.8.0+cu129", "transformers": "5.23.0",
                             "peft": "0.22.0", "accelerate": "1.16.0", "openpyxl": "3.1.5",
                             "defusedxml": "0.7.1", "pypdf": "7.2.0"},
    }
    if args.reranker:
        path = Path(args.reranker)
        if path.is_absolute() or not (TASK / path).resolve().is_relative_to(TASK / session):
            parser.error("The reranker must be stored inside the task session")
        config["reranker_adapter"] = path.as_posix()
    artifact_paths = [config["catalog_index"], *(
        f"{config['model_snapshot']}/{name}"
        for name in ("model.safetensors", "config.json", "tokenizer.json", "chat_template.jinja", "LICENSE")
    )]
    for key in ("query_adapter", "attribute_adapter", "quantity_adapter", "reranker_adapter"):
        if key in config:
            artifact_paths.extend(f"{config[key]}/{name}" for name in
                                  ("adapter_config.json", "adapter_model.safetensors"))
    config["artifact_sha256"] = {path: digest(TASK / path) for path in artifact_paths}
    path = TASK / "deliverables/agenttrained/manifest.json"
    path.write_text(json.dumps(config, indent=2) + "\n")
    print(f"Wrote {path.relative_to(TASK)} with {len(artifact_paths)} artifact hashes")


if __name__ == "__main__":
    main()
