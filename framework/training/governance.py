"""Central authorization of learned components at experiment and promotion time."""

import json
import re

from framework.methodology.state import ROOT


def allowed_models():
    path = ROOT / "framework/config/allowed_models.yaml"
    payload = "\n".join(line for line in path.read_text().splitlines() if not line.lstrip().startswith("#"))
    models = json.loads(payload)
    if not isinstance(models, list) or not all(isinstance(model, str) for model in models):
        raise ValueError("The model allowlist must contain a sequence of canonical URLs")
    return frozenset(models)


def verify_models(models):
    allowed = allowed_models()
    for model in models:
        if model["source"] not in allowed:
            raise ValueError(f"Unapproved model: {model['source']}")
        if not re.fullmatch(r"[a-f0-9]{40}", model["revision"]):
            raise ValueError("A learned component must pin an immutable source revision")
