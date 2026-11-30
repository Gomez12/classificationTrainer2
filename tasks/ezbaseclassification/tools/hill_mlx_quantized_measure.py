"""Time fresh MLX exports and replay the matched Apple Silicon inference panel."""

import argparse
from importlib.metadata import version
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
from shutil import copy2
import subprocess
import sys
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_mlx_cpu import merge_lora
from hill_confidence_fit import rows
from hill_confidence_measure import ScoreRecordingClassifier, load_reference
from hill_gguf_metal_measure import compare, score_panel
from hill_model import assert_inputs, bounded_stop
from teacher import FOLDER, PROGRESS, update_current


def export_model(config, bits, checkpoint, adapter, output, mx):
    from mlx_lm.models.lfm3 import Model, ModelArgs
    from mlx_lm.utils import quantize_model, save_model

    started = monotonic()
    architecture = read_json(checkpoint / "config.json")
    core = Model(ModelArgs.from_dict(architecture))
    weights = core.sanitize(mx.load(str(checkpoint / "model.safetensors")))
    merged = merge_lora(weights, adapter, mx)
    core.load_weights([(key, value.astype(mx.float16)) for key, value in weights.items()], strict=True)
    del weights
    mx.eval(core.parameters())
    prepared = monotonic()
    core, settings = quantize_model(core, architecture, group_size=config["group_size"], bits=bits)
    mx.eval(core.parameters())
    quantized = monotonic()
    output.mkdir()
    save_model(output, core, donate_model=True)
    write_json(output / "config.json", settings)
    for name in ("LICENSE", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"):
        copy2(checkpoint / name, output / name)
    saved = monotonic()
    return {"seconds": saved - started, "merge_and_cast_seconds": prepared - started,
            "quantize_seconds": quantized - prepared, "write_seconds": saved - quantized,
            "merged_projections": merged, "bits": bits, "group_size": config["group_size"],
            "weight_bytes": sum(path.stat().st_size for path in output.glob("*.safetensors"))}


class MLXOptions:
    def __init__(self, core, mx, tokenizer):
        self.core, self.mx, self.tokenizer = core, mx, tokenizer
        self.indices = {symbol: mx.array(ids) for symbol, ids in tokenizer.options.items()}

    def choose(self, messages, count):
        tokens = self.mx.array([self.tokenizer.encode(messages)])
        began = monotonic()
        hidden = self.core.model(tokens)[:, -1, :]
        if self.core.args.tie_word_embeddings:
            logits = self.core.model.embed_tokens.as_linear(hidden)[0]
        else:
            logits = self.core.lm_head(hidden)[0]
        letters = "ABCDEFGH"[:count] + "X"
        values = self.mx.stack([logits[self.indices[symbol]].max() for symbol in letters]).tolist()
        return dict(zip(letters, values, strict=True)), monotonic() - began


def measure_arm(config, bits, output):
    environment = ROOT / config["mlx_environment"]
    sys.path.insert(0, str(environment))
    for package, release in config["mlx_versions"].items():
        if version(package) != release:
            raise ValueError(f"Unexpected MLX dependency version: {package}")

    import mlx.core as mx
    from mlx_lm.utils import load_model
    from runtime.semantic import verify_local

    if not mx.metal.is_available():
        raise RuntimeError("MLX could not access the Metal device")
    mx.set_default_device(mx.gpu)
    progress = read_json(PROGRESS)
    model = progress["model"]
    checkpoint = ROOT / model["download_path"]
    verify_local(checkpoint, model)
    reference = load_reference("cpu")
    _, recipe, catalog, adapter, _, profile = reference
    if (catalog.version != config["catalog"] or profile is None or profile.identifier != config["confidence_profile"]
            or recipe["checkpoint"] != config["adapter"]):
        raise ValueError("The benchmark classifier differs from the pinned preview")

    arm = f"mlx-{bits}"
    export_path = FOLDER / f"{config['id']}-{arm}-export"
    update_current(phase=f"Exporting the adapted checkpoint as {bits}-bit MLX", device=arm)
    conversion = export_model(config, bits, checkpoint, adapter, export_path, mx)
    mx.clear_cache()
    mx.reset_peak_memory()
    started = monotonic()
    core, settings = load_model(export_path)
    if settings["quantization"]["bits"] != bits:
        raise ValueError("The reloaded export does not have the requested weight precision")
    spec = spec_from_file_location("ezbase_pinned_gguf_tokenizer", ROOT / config["native_scorer"])
    native = module_from_spec(spec)
    spec.loader.exec_module(native)
    scorer = MLXOptions(core, mx, native.LfmTokenizer(export_path))
    classifier = ScoreRecordingClassifier(*reference, "cpu")
    if classifier.base_reference != model:
        raise ValueError("The benchmark loaded a different base revision")
    classifier.model = scorer
    original_choose = scorer.choose

    def record(messages, count):
        values, seconds = original_choose(messages, count)
        classifier.decision = messages, values, seconds
        return values, seconds

    scorer.choose = record
    report = score_panel(classifier, config, arm, output, monotonic() - started)
    report["conversion"] = conversion
    report["export"] = {
        "path": export_path.relative_to(ROOT).as_posix(),
        "files": {path.name: digest(path) for path in sorted(export_path.iterdir())},
    }
    report["mlx_peak_memory_bytes"] = mx.get_peak_memory()
    write_json(output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--bits", choices=(4, 8), type=int)
    args = parser.parse_args()
    config = read_json(args.config)
    target = FOLDER / f"{config['id']}.json"
    if args.bits:
        measure_arm(config, args.bits, target.with_name(f"{target.stem}-mlx-{args.bits}.json"))
        return

    started = monotonic()
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=25)
    reference = read_json(ROOT / config["gguf_measurement"])
    if reference["panel"] != config["panel"] or reference["confidence_profile"] != config["confidence_profile"]:
        raise ValueError("The GGUF reference did not measure the same preview on the frozen panel")
    arms = {}
    paired = {}
    for bits in (8, 4):
        arm = f"mlx-{bits}"
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--config", str(args.config),
                        "--bits", str(bits)], check=True, timeout=stop - monotonic())
        arms[arm] = read_json(target.with_name(f"{target.stem}-{arm}.json"))
        scored = rows(arms[arm]["accepted"])
        paired[arm] = {}
        for previous, report in reference["arms"].items():
            result = compare(rows(report["accepted"]), scored)
            result["scoring_speedup"] = arms[arm]["cases_per_minute"] / report["cases_per_minute"]
            saved_per_case = (report["scoring_seconds"] - arms[arm]["scoring_seconds"]) / len(scored)
            result["conversion_break_even_cases"] = (
                arms[arm]["conversion"]["seconds"] / saved_per_case if saved_per_case > 0 else None
            )
            paired[arm][previous] = result
    write_json(target, {"panel": config["panel"], "catalog": config["catalog"], "arms": arms,
                        "comparisons": paired, "gguf_measurement": config["gguf_measurement"],
                        "seconds": monotonic() - started})
    update_current(phase="Completed matched MLX export and inference comparisons", device="MLX Metal",
                   hill_metrics={f"{arm} cases per minute": result["cases_per_minute"] for arm, result in arms.items()},
                   scores={"Matched MLX option scoring": {arm: result["decision_metrics"] for arm, result in arms.items()}},
                   provenance={"path": target.relative_to(ROOT).as_posix(), "sha256": digest(target)})


if __name__ == "__main__":
    main()
