"""Compare matched option scoring on PyTorch MPS and GGUF Metal."""

import argparse
import ctypes
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import ceil, isfinite
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import monotonic

from baseline import summarize
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_confidence_measure import ScoreRecordingClassifier, load_reference
from hill_model import assert_inputs, bounded_stop
from hill_preview_acceleration import comparisons, macos_peak_memory
from hill_preview_device_compare import DevicePreview, require_device
from teacher import FOLDER, PROGRESS, update_current


def load_metal_model(config, arm):
    # Reuse the pinned native scorer's C ABI, tokenizer, single-token scoring and cleanup.
    spec = spec_from_file_location("ezbase_pinned_gguf", ROOT / config["native_scorer"])
    native = module_from_spec(spec)
    spec.loader.exec_module(native)
    runtime = ROOT / config["metal_runtime"]

    class MetalModel(native.Q4Model):
        def __init__(self):
            self.ctx = self.model = None
            self.tokenizer = native.LfmTokenizer(ROOT / config["tokenizer"])
            self.llama = ctypes.CDLL(str(runtime / "libllama.dylib"))
            ggml = ctypes.CDLL(str(runtime / "libggml.dylib"))
            for name, returns, inputs in native.RUNTIME:
                native.bind(self.llama, name, returns, inputs)
            self.llama.llama_backend_init()
            supports_offload = native.bind(self.llama, "llama_supports_gpu_offload", native.B, ())
            device_by_name = native.bind(ggml, "ggml_backend_dev_by_name", native.P, (native.C,))
            metal = device_by_name(b"MTL0")
            if not supports_offload() or not metal:
                raise RuntimeError("The pinned llama.cpp runtime cannot access the requested Metal device")
            devices = (native.P * 2)(metal, None)
            params = self.llama.llama_model_default_params()
            params.devices = ctypes.cast(devices, native.P)
            params.n_gpu_layers = 999
            self.model = self.llama.llama_model_load_from_file(os.fsencode(ROOT / config["arms"][arm]), params)
            if not self.model:
                raise RuntimeError(f"Could not load {arm} on Metal")
            try:
                vocab = self.llama.llama_model_get_vocab(self.model)
                if self.llama.llama_vocab_n_tokens(vocab) <= max(self.tokenizer.tokenizer.get_vocab().values()):
                    raise ValueError("The GGUF vocabulary differs from the pinned tokenizer")
                context = self.llama.llama_context_default_params()
                context.n_ctx = config["context_tokens"]
                context.n_batch = context.n_ubatch = 512
                context.n_outputs_max = 1
                context.n_threads = context.n_threads_batch = config["cpu_threads"]
                context.offload_kqv = context.op_offload = True
                context.no_perf = True
                self.context = context.n_ctx
                self.batch = context.n_batch
                self.ctx = self.llama.llama_init_from_model(self.model, context)
                if not self.ctx:
                    raise RuntimeError("Could not initialize the Metal GGUF context")
                self.memory = self.llama.llama_get_memory(self.ctx)
                if not self.memory:
                    raise RuntimeError("The Metal model did not provide inference memory")
            except Exception:
                self.close()
                raise

    return MetalModel()


class MetalGGUFPreview(ScoreRecordingClassifier):
    def __init__(self, reference, config, arm):
        super().__init__(*reference, "cpu")
        self.config = config
        self.arm = arm

    def warm(self):
        self.model = load_metal_model(self.config, self.arm)
        choose = self.model.choose

        def record(messages, count):
            values, seconds = choose(messages, count)
            self.decision = messages, values, seconds
            return values, seconds

        self.model.choose = record


def token_identity(classifier, arm):
    messages, scores, _ = classifier.decision
    if arm == "mps":
        model = classifier.model
        tokens = model.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_dict=True, return_tensors="pt",
        )["input_ids"][0].tolist()
        options = model.tokens
    else:
        tokenizer = classifier.model.tokenizer
        tokens, options = tokenizer.encode(messages), tokenizer.options
    return sha256(json.dumps([tokens, {symbol: sorted(set(options[symbol])) for symbol in scores}],
                             sort_keys=True).encode()).hexdigest()


def measure_arm(config, arm, output):
    launch_time = monotonic()
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    os.environ.setdefault("HF_MODULES_CACHE", str(ROOT / ".artifacts/ezbaseclassification/web-test/transformers-modules"))
    progress = read_json(PROGRESS)
    reference = load_reference("cpu")
    _, recipe, catalog, _, _, profile = reference
    if (catalog.version != config["catalog"] or profile is None or profile.identifier != config["confidence_profile"]
            or recipe["checkpoint"] != config["adapter"]):
        raise ValueError("The benchmark classifier differs from the pinned preview")
    if arm == "mps":
        import torch

        require_device(torch, "mps")
        classifier = DevicePreview(reference, "mps")
    else:
        classifier = MetalGGUFPreview(reference, config, arm)
    if classifier.base_reference != progress["model"]:
        raise ValueError("The benchmark loaded a different base revision")
    classifier.warm()
    startup = monotonic() - launch_time
    try:
        write_json(output, score_panel(classifier, config, arm, output, startup))
    finally:
        if arm != "mps":
            classifier.model.close()


def score_panel(classifier, config, arm, output, startup):
    warm_started = monotonic()
    for row in rows(config["warmup"]):
        classifier.measure(row)
    warmup_time = monotonic() - warm_started
    measured = []
    cases = rows(config["panel"])
    for row in cases:
        began = monotonic()
        result = classifier.measure(row)
        result["case_seconds"] = monotonic() - began
        if classifier.decision is None or not result["scores"]:
            raise ValueError(f"Expected a model forward for the frozen benchmark case {row['id']}")
        result["token_identity"] = token_identity(classifier, arm)
        if "cohort" in row:
            result["cohort"] = row["cohort"]
        measured.append(result)
        if len(measured) % config.get("progress_interval", 16) == 0:
            update_current(phase=f"{arm} measured {len(measured)} of {len(cases)} matched cases",
                           device=arm, hill_metrics={"measured cases on this arm": len(measured)})
    forwards = [row["seconds"] for row in measured]
    latencies = sorted(row["case_seconds"] for row in measured)
    case_seconds = sum(latencies)
    return {
        "startup_seconds": startup, "warmup_seconds": warmup_time,
        "forward_seconds": sum(forwards), "median_forward_seconds": median(forwards),
        "scoring_seconds": case_seconds, "cases_per_minute": len(measured) * 60 / case_seconds,
        "median_case_seconds": median(latencies), "p95_case_seconds": latencies[ceil(0.95 * len(latencies)) - 1],
        "decision_metrics": summarize(measured), "peak_rss_bytes": macos_peak_memory(),
        "accepted": persist(output.with_suffix(".jsonl.gz"), measured),
    }


def compare(earlier, later):
    previous = {row["id"]: row for row in earlier}
    if previous.keys() != {row["id"] for row in later} or len(earlier) != len(later):
        raise ValueError("The compared traces must cover the same cases")
    counts, changes = comparisons(later, previous)
    drift = []
    decisions = []
    for row in later:
        old = previous[row["id"]]
        if row["token_identity"] != old["token_identity"] or row["scores"].keys() != old["scores"].keys():
            raise ValueError(f"Mismatched input or output option token IDs for {row['id']}")
        anchor = old["answer"]
        drift.append(max(abs((row["scores"][key] - row["scores"][anchor])
                             - (old["scores"][key] - old["scores"][anchor])) for key in old["scores"]))
        if (row["status"], row["prediction"]) != (old["status"], old["prediction"]):
            fields = ("status", "prediction", "reason", "answer", "confidence")
            decisions.append({"id": row["id"], "expected": row["expected"],
                              "before": {key: old[key] for key in fields},
                              "after": {key: row[key] for key in fields}})
    if not drift or not all(map(isfinite, drift)):
        raise ValueError("The comparison requires finite scores from matched cases")
    return {"counts": counts, "changed_decisions": len(decisions), "example_changes": changes,
            "decision_examples": decisions[:20],
            "median_max_centered_logit_delta": median(drift), "max_centered_logit_delta": max(drift)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--arm")
    args = parser.parse_args()
    config = read_json(args.config)
    target = FOLDER / f"{config['id']}.json"
    if args.arm:
        measure_arm(config, args.arm, target.with_name(f"{target.stem}-{args.arm}.json"))
        return

    started = monotonic()
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=25)
    archived_arms = {}
    if config.get("reference_measurement"):
        reference = read_json(ROOT / config["reference_measurement"])
        for key in ("panel", "catalog", "confidence_profile"):
            if reference[key] != config[key]:
                raise ValueError(f"The reference measurement differs on {key}")
        archived_arms = reference["arms"]
    artifacts = {}
    for arm in config["arm_order"]:
        update_current(phase=f"Loading {arm} for exact option scoring", device=arm,
                       hill_metrics={"measured cases on this arm": 0})
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                        "--config", str(args.config), "--arm", arm], check=True, timeout=stop - monotonic())
        artifacts[arm] = read_json(target.with_name(f"{target.stem}-{arm}.json"))
    available = {**archived_arms, **artifacts}
    default_pairs = [("mps", "f16-metal"), ("mps", "q8-metal"), ("f16-metal", "q8-metal")]
    pairs = config.get("comparison_pairs", default_pairs)
    results = {arm: rows(available[arm]["accepted"]) for arm in {arm for pair in pairs for arm in pair}}
    matched = {}
    for baseline, candidate in pairs:
        stats = compare(results[baseline], results[candidate])
        earlier, later = available[baseline], available[candidate]
        stats["scoring_speedup"] = later["cases_per_minute"] / earlier["cases_per_minute"]
        stats["forward_speedup"] = earlier["forward_seconds"] / later["forward_seconds"]
        matched[f"{baseline} -> {candidate}"] = stats
    summary = {"catalog": config["catalog"], "confidence_profile": config["confidence_profile"],
               "panel": config["panel"], "arms": artifacts, "comparisons": matched,
               "seconds": monotonic() - started}
    write_json(target, summary)
    update_current(phase="Completed matched option scoring comparisons",
                   device="Metal", hill_metrics={
                       "paired cases": config["panel"]["records"],
                       **{f"{arm} cases per minute": report["cases_per_minute"] for arm, report in artifacts.items()},
                   }, scores={"Matched option scoring": {arm: report["decision_metrics"]
                                                        for arm, report in artifacts.items()}},
                   provenance={"path": target.relative_to(ROOT).as_posix(), "sha256": digest(target)})


if __name__ == "__main__":
    main()
