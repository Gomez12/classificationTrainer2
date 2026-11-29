"""Compare the exact preview policy on CPU and an explicitly selected accelerator."""

import argparse
import gc
from math import isfinite
import os
from pathlib import Path
from platform import system
from time import monotonic

from baseline import summarize
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_confidence_measure import ScoreRecordingClassifier, load_reference
from hill_model import assert_inputs, bounded_stop
from hill_preview_acceleration import comparisons, macos_peak_memory
from teacher import FOLDER, PROGRESS, update_current


class DevicePreview(ScoreRecordingClassifier):
    def __init__(self, reference, target):
        super().__init__(*reference, "cpu")
        self.target = target

    def warm(self):
        super().warm()
        if self.target == "cpu":
            return
        # Keep the identical base/adapter weights and their Float32 CPU dtype.
        # Change only the tensor device in this isolated evaluation instance.
        self.model.model.to(self.target)
        self.model.device = self.target


def require_device(torch, device):
    if device == "mps":
        available = system() == "Darwin" and torch.backends.mps.is_available()
    elif device == "cuda":
        available = torch.cuda.is_available()
    else:
        raise ValueError(f"Unsupported accelerator {device!r}")
    if not available:
        raise RuntimeError(f"{device} is unavailable in this process")
    result = torch.arange(4, dtype=torch.float32, device=device).square().cpu().tolist()
    if result != [0.0, 1.0, 4.0, 9.0]:
        raise RuntimeError(f"{device} produced an invalid result for the startup probe")


def measure_arm(reference, device, cases, stop, output, model_reference):
    started = monotonic()
    classifier = DevicePreview(reference, device)
    if classifier.base_reference != model_reference:
        raise ValueError("The device comparison loaded an unregistered base revision")
    classifier.warm()
    model_ready = monotonic()
    measured = []
    for index, row in enumerate(cases, start=1):
        if monotonic() >= stop:
            raise TimeoutError(f"{device} measured only {len(measured)} of {len(cases)} frozen cases")
        outcome = classifier.measure(row)
        if (outcome["confidence"] is not None) != (outcome["status"] == "classified"):
            raise ValueError("The preview returned confidence on the wrong decision status")
        measured.append(outcome)
        if index % 6 == 0:
            update_current(phase=f"Measured {index} of {len(cases)} on {device}",
                           hill_metrics=summarize(measured), device=device)
    result = {
        "backend": device, "startup_seconds": model_ready - started,
        "scoring_seconds": monotonic() - model_ready, "forward_seconds": sum(row["seconds"] for row in measured),
        "decision_metrics": summarize(measured), "accepted": persist(output, measured),
    }
    return measured, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    started = monotonic()
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=20)
    os.environ.setdefault("HF_MODULES_CACHE", str(ROOT / ".artifacts/ezbaseclassification/web-test/transformers-modules"))
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    import torch

    device = config["accelerator"]
    require_device(torch, device)
    reference = load_reference("cpu")
    _, recipe, catalog, _, _, profile = reference
    if (catalog.version != config["catalog"] or profile is None
            or profile.identifier != config["confidence_profile"] or recipe["checkpoint"] != config["adapter"]):
        raise ValueError("The configured preview no longer matches the signed CPU reference")
    cases = rows(config["panel"])
    target = FOLDER / f"{config['id']}.json"
    cpu, baseline = measure_arm(reference, "cpu", cases, stop,
                                target.with_name(target.stem + "-cpu.jsonl.gz"), progress["model"])
    gc.collect()
    candidate, challenger = measure_arm(reference, device, cases, stop,
                                        target.with_name(target.stem + f"-{device}.jsonl.gz"), progress["model"])
    paired, changed = comparisons(candidate, {row["id"]: row for row in cpu})
    drift = []
    for old, new in zip(cpu, candidate, strict=True):
        if old["scores"]:
            center = old["answer"]
            drift.extend(abs((old["scores"][key] - old["scores"][center])
                             - (new["scores"][key] - new["scores"][center])) for key in old["scores"])
    if not all(map(isfinite, drift)):
        raise ValueError("The device comparison encountered a nonfinite score difference")
    report = {
        "catalog": catalog.version, "confidence_profile": profile.identifier, "panel": config["panel"],
        "baseline": baseline, "candidate": challenger, "paired": paired, "changes": changed,
        "max_centered_score_difference": max(drift, default=0.0),
        "peak_rss_bytes_on_macos": macos_peak_memory(), "seconds": monotonic() - started,
        "scope": "Matched evaluation only; the signed confidence calibration remains CPU-specific.",
    }
    write_json(target, report)
    update_current(phase=f"Compared {len(cases)} matched decisions on CPU and {device}",
                   scores={"Device parity": {"CPU": baseline["decision_metrics"], device: challenger["decision_metrics"]}},
                   hill_metrics={**paired, "cpu_scoring_seconds": baseline["scoring_seconds"],
                                 "accelerator_scoring_seconds": challenger["scoring_seconds"]},
                   provenance={"path": target.relative_to(ROOT).as_posix(), "sha256": digest(target)}, device=device)


if __name__ == "__main__":
    main()
