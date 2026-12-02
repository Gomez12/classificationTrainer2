"""Key baseline predictions to request, model, adapter and decode fingerprints."""

from hashlib import sha256
import json

from experiment import ROOT, TASK, digest, read_json, write_json


def fingerprint(model_config, checkpoint, batch, tokens):
    implementation = (TASK / "tools/experiment.py", TASK / "tools/five_decode.py")
    return {
        "model": digest(model_config),
        "adapter": {path.name: digest(path) for path in sorted(checkpoint.iterdir()) if path.is_file()},
        "implementation": {path.relative_to(ROOT).as_posix(): digest(path) for path in implementation},
        "eval_batch": batch,
        "max_new_tokens": tokens,
    }


def cache_path(cache_dir, fingerprint, rows):
    payload = json.dumps({"decoder": fingerprint, "rows": rows}, ensure_ascii=False, sort_keys=True)
    return cache_dir / (sha256(payload.encode()).hexdigest() + ".json")


def reused(path):
    return read_json(path)["outputs"] if path.is_file() else None


def persist(path, source, outputs):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {"source_stage": source, "outputs": outputs})
