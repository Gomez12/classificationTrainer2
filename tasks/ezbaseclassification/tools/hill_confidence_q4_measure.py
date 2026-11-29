"""Capture option scores from the existing Q4 preview on the local CPU."""

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import platform
from statistics import median
from time import monotonic

from baseline import summarize
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_archive import reference_key
from hill_confidence_fit import rows
from hill_model import assert_inputs, bounded_stop
from teacher import FOLDER, PROGRESS, update_current


def portable_module(path):
    spec = importlib.util.spec_from_file_location("ezbase_q4_preview", path / "classify.py")
    package = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(package)
    return package


def scorer(package, alternate_model=None):
    class RecordingPreview(package.ReferenceClassifier):
        def warm(self):
            if alternate_model is None:
                super().warm()
            else:
                path, checksum = alternate_model
                self.model = package.Q4Model(path, package.ROOT.parent / "llama", checksum)
            score = self.model.choose

            def record(messages, count):
                scores, seconds = score(messages, count)
                self.forward = messages, scores, seconds
                return scores, seconds

            self.model.choose = record

    return RecordingPreview


def alternate_model(config, app):
    specification = config.get("alternate_gguf")
    if not specification:
        return None
    path = (ROOT / specification["path"]).resolve()
    if not path.is_relative_to(ROOT) or config["inputs"].get(specification["path"]) != specification["sha256"]:
        raise ValueError("The alternate precision model is not fingerprinted")
    directory = FOLDER / f"{config['id']}-model"
    directory.mkdir()
    for filename in ("tokenizer.json", "special_tokens_map.json", "chat_template.jinja"):
        (directory / filename).symlink_to(app / "model" / filename)
    local = directory / path.name
    local.symlink_to(path)
    return local, specification["sha256"]


def score_row(package, preview, row, baseline, backend, float32):
    from runtime.ingest import Product

    preview.forward = None
    product = Product(row.get("source", "<frozen article>"), row.get("location", row["id"]),
                      row.get("product_id", row["id"]), row.get("supplier_id"),
                      row["evidence"], row["language"], row.get("reason"))
    result = preview.classify(product)
    entry = result["Classification"][0]
    if entry["Status"] == "error":
        raise RuntimeError(f"The packaged Q4 preview returned {entry['Reason']}")
    if entry["Confidence"] is not None:
        raise ValueError("This measurement expects the raw packaged Q4 preview")
    options = baseline["menu"]
    choice_locale = product.language
    if product.language == "und" and preview.choice_locale and preview.choice_locale.match(product.evidence) == preview.typed_locale:
        choice_locale = preview.typed_locale
    if any(row[key] != baseline[key] for key in ("expected", "group", "language", "format")):
        raise ValueError("The Q4 source and Float32 receipt describe different products")
    if choice_locale != baseline["choice_locale"] or row["menu"] != options:
        raise ValueError("Locale or shortlist differs between backends")
    detail = entry["EzBaseClassification"]
    path = "/".join(detail[f"Classification{depth}Id"] for depth in range(1, 5)) if detail else None
    recorded = {
        **{key: baseline[key] for key in ("id", "group", "expected", "kind", "format", "language", "fixture_language")},
        "menu": options, "choice_locale": choice_locale, "prediction": path, "status": entry["Status"],
        "reason": entry["Reason"], "confidence": None, "reference_key": None, "scores": {}, "answer": "X",
        "seconds": 0.0, "baseline_prediction": baseline["prediction"], "baseline_status": baseline["status"],
        "baseline_seconds": baseline["seconds"], "baseline_answer": baseline["answer"], "max_logit_difference": None,
    }
    if preview.forward:
        messages, scores, seconds = preview.forward
        recipe = preview.recipe
        expected = package.prompt(replace(product, language=choice_locale), preview.catalog, options,
                                  preview.instructions,
                                  unknown_choice_locales=recipe["catalog_option_aliases_for_unknown_language"])
        if expected != messages or scores.keys() != baseline["scores"].keys():
            raise ValueError("The packaged preview changed the frozen model prompt or options")
        original = reference_key(float32["model_revision"], float32["adapter_files"], messages, options,
                                 recipe["rank_margins"])
        if original != baseline["reference_key"]:
            raise ValueError("The packaged prompt differs from the frozen Float32 forward")
        body = {"backend": backend, "messages": messages, "menu": options, "policy": recipe["rank_margins"]}
        key = sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        recorded.update(
            scores=scores, seconds=seconds, answer=max(scores, key=scores.get), reference_key=key,
            max_logit_difference=max(abs(score - baseline["scores"][letter]) for letter, score in scores.items()),
        )
    elif baseline["scores"]:
        raise ValueError("The Q4 preview did not reach the matched Float32 forward")
    return recorded


def measurement(outcomes):
    timed = [row for row in outcomes if row["seconds"] > 0 and row["baseline_seconds"] > 0]
    return {
        "q4_decisions": summarize(outcomes),
        "float32_decisions": summarize([
            {**row, "prediction": row["baseline_prediction"], "answer": row["baseline_answer"],
             "seconds": row["baseline_seconds"]} for row in outcomes
        ]),
        "same_decision": sum(row["prediction"] == row["baseline_prediction"] and row["status"] == row["baseline_status"]
                             for row in outcomes),
        "median_q4_forward_seconds": median(row["seconds"] for row in timed) if timed else None,
        "median_float32_forward_seconds": median(row["baseline_seconds"] for row in timed) if timed else None,
        "median_paired_forward_speedup": median(row["baseline_seconds"] / row["seconds"] for row in timed) if timed else None,
        "median_max_logit_difference": median(row["max_logit_difference"] for row in timed) if timed else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    began = monotonic()
    stop = bounded_stop(began, config, read_json(PROGRESS), reserve=25)
    app = ROOT / config["app"]
    package = portable_module(app)
    metadata, recipe, catalog, typed_locale = package.load_reference()
    if catalog.version != config["catalog"] or metadata["backend"] != config["backend"]:
        raise ValueError("The portable score reference changed")
    for name, expected in config["recipe"].items():
        if recipe[name] != expected:
            raise ValueError("The Q4 and Float32 decision recipes differ")
    signature = {
        "engine": metadata["backend"], "machine": platform.machine(), "host": platform.system(),
        "gguf_sha256": recipe["gguf_sha256"], "app_reference_sha256": digest(app / "reference.json"),
        "native_library_sha256": digest(app.parent / "llama/libllama.dylib"),
    }
    alternate = alternate_model(config, app)
    precision = "Q4_K_M"
    if alternate is not None:
        precision = config["alternate_gguf"]["precision"]
        signature.update(gguf_sha256=alternate[1], weight_precision=precision)
    preview = scorer(package, alternate)(metadata, recipe, catalog, typed_locale, "cpu")
    reports, seen, forward_count = {}, 0, 0
    try:
        for cohort, file in config["cohorts"].items():
            archived = read_json(ROOT / file)
            if archived["catalog"] != catalog.version:
                raise ValueError("The comparison archive belongs to another catalog")
            baseline = {row["id"]: row for row in rows(archived["accepted"])}
            outcomes = []
            for row in rows(archived["panel"]):
                if monotonic() >= stop:
                    raise TimeoutError("The bounded Q4 measurement did not reach every frozen case")
                measured = score_row(package, preview, row, baseline[row["id"]], signature, config["float32"])
                outcomes.append(measured)
                seen += 1
                forward_count += bool(measured["scores"])
                if seen % 35 == 0:
                    update_current(phase=f"Measured {seen} matched {precision} GGUF and Float32 articles",
                                   hill_metrics={"matched choices": seen, "fresh GGUF forwards": forward_count}, device="cpu")
            output = FOLDER / f"{config['id']}-{cohort}.jsonl.gz"
            reports[cohort] = {"panel": archived["panel"], "accepted": persist(output, outcomes),
                               "float32_source": file, "measurements": measurement(outcomes)}
    finally:
        if preview.model is not None:
            preview.model.close()
    output = FOLDER / f"{config['id']}.json"
    result = {"catalog": catalog.version, "backend": signature, "precision": precision, "cohorts": reports,
              "records": seen, "q4_forwards": forward_count, "seconds": monotonic() - began}
    write_json(output, result)
    update_current(phase=f"Captured {precision} scores through the native CPU GGUF runtime",
                   hill_metrics={"matched choices": seen, "fresh GGUF forwards": forward_count},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
