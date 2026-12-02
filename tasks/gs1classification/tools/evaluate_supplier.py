"""Score complete runtime decisions on matched, reviewed supplier groups."""

import argparse
from collections import Counter
import gc
from hashlib import sha256
from importlib.metadata import version
import json
from math import comb
import os
import platform
import shutil
import subprocess
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace

from semantic import ASSETS, TASK, digest, read_tsv

sys.path.insert(0, str(TASK / "deliverables/agenttrained/runtime"))
from infer import Engine, result


def evaluate(config, cases):
    engine = Engine(config, with_enrichment=False, requirements_profile=None)
    args = SimpleNamespace(target_market=None, requirements_profile=None, same_packaging=False)
    counts = Counter()
    predictions = []
    started = monotonic()
    for case in cases:
        row = {
            "product_id": case["product_id"], "supplier_id": case["supplier_id"],
            "gtin": case["gtin"], "source": case["source_locator"],
            "evidence": {case["locale"]: case["evidence"]},
        }
        actual = result(engine, row, args)
        expected = case["brick"]
        prediction = actual["brick_code"] or "abstain"
        if prediction != "abstain" and prediction not in engine.catalog:
            raise ValueError("Runtime returned an unknown GPC brick")
        counts["correct"] += prediction == expected
        counts["eligible"] += expected != "abstain"
        counts["eligible_correct"] += prediction == expected != "abstain"
        counts["abstained"] += prediction == "abstain"
        counts["correctly_abstained"] += prediction == expected == "abstain"
        predictions.append({"source_group": case["source_group"], "locale": case["locale"],
                            "brick": expected, "prediction": prediction,
                            "source_locator": case["source_locator"]})
    elapsed = monotonic() - started
    torch = engine.torch
    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"n": len(cases), **dict(counts), "seconds": elapsed, "predictions": predictions}


def runtime_fingerprint(config):
    snapshot = TASK / config["model_snapshot"]
    runtime_tools = (
        "catalog.py", "semantic.py", "semantic_attributes.py", "semantic_reranker.py",
        "semantic_retrieval.py",
    )
    paths = [
        Path(__file__),
        *(Path(__file__).parent / name for name in runtime_tools),
        *Path(Engine.__init__.__code__.co_filename).parent.glob("*.py"),
        *(path for path in snapshot.iterdir() if path.is_file() and path.suffix != ".safetensors"),
        TASK / "references/sources.json",
        TASK / "references/raw/gpc/2026-11/schema.zip",
        TASK / "references/raw/benelux-diy/2026-11-14/model.zip",
    ]
    vendored = not bool(os.environ.get("GS1_USE_VENV_PACKAGES"))
    if vendored:
        for package in ("transformers", "peft", "accelerate"):
            directory = ASSETS / "python" / f"teacher-{package}"
            paths.extend(directory.glob(f"{package}-*.dist-info/RECORD"))
    else:
        paths.append(TASK / "tools/macos-arm64.requirements.txt")
    files = {str(path.relative_to(TASK)): digest(path) for path in sorted(paths)}
    for artifact, expected in config["artifact_sha256"].items():
        source = TASK / artifact
        actual = digest(source)
        if actual != expected:
            raise ValueError(f"Artifact checksum mismatch: {artifact}")
        files[artifact] = actual
    gpu = None
    if nvidia_smi := shutil.which("nvidia-smi"):
        probed = subprocess.run([
            nvidia_smi, "--query-gpu=name,driver_version", "--format=csv,noheader",
        ], capture_output=True, text=True, timeout=10, check=False)
        if probed.returncode == 0:
            gpu = probed.stdout.strip()
    environment = {"python": sys.version, "platform": platform.platform(),
                   "torch": version("torch"), "gpu": gpu,
                   "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                   "vendored_packages": vendored}
    return sha256(json.dumps([files, environment], sort_keys=True).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("challenger", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reuse-baseline", type=Path,
                        help="Reuse a paired receipt's baseline when all recorded fingerprints match")
    args = parser.parse_args()
    output = (TASK / args.output).resolve()
    if not output.is_relative_to(ASSETS / "sessions"):
        raise ValueError("Write evaluation under task sessions")
    cases = read_tsv(args.panel)
    if not cases or len({case["source_group"] for case in cases}) != len(cases):
        raise ValueError("Expected one case per nonempty supplier group")
    if any(not case["source_group"] or case["review"] != "teacher_reviewed" for case in cases):
        raise ValueError("Evaluation requires reviewed supplier groups")
    receipt = {"panel_sha256": digest(TASK / args.panel)}
    previous = json.loads((TASK / args.reuse_baseline).read_text()) if args.reuse_baseline else {}
    for label in ("baseline", "challenger"):
        path = TASK / getattr(args, label)
        config = json.loads(path.read_text())
        receipt[label + "_sha256"] = digest(path)
        receipt[label + "_runtime_sha256"] = runtime_fingerprint(config)
        matching_baseline = label == "baseline" and all(
            previous.get(key) == receipt[key]
            for key in ("panel_sha256", "baseline_sha256", "baseline_runtime_sha256")
        )
        if matching_baseline:
            predictions = previous["baseline"]["predictions"]
            if [row["source_group"] for row in predictions] != [row["source_group"] for row in cases]:
                raise ValueError("Prior baseline predictions do not match the panel groups")
            receipt["baseline"] = previous["baseline"]
            receipt["baseline_reused_from"] = str(args.reuse_baseline)
        else:
            receipt[label] = evaluate(config, cases)
        print(label, {k: v for k, v in receipt[label].items() if k != "predictions"}, flush=True)
    pairs = list(zip(receipt["baseline"]["predictions"], receipt["challenger"]["predictions"], strict=True))
    receipt["wins"] = sum(a["prediction"] != a["brick"] == b["prediction"] for a, b in pairs)
    receipt["losses"] = sum(a["prediction"] == a["brick"] != b["prediction"] for a, b in pairs)
    wins, losses = receipt["wins"], receipt["losses"]
    discordant = wins + losses
    receipt["exact_accuracy_delta_pp"] = 100 * (wins - losses) / len(pairs)
    receipt["paired_exact_p"] = min(1.0, 2 * sum(comb(discordant, k)
                                               for k in range(min(wins, losses) + 1))
                                    / (2 ** discordant))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
