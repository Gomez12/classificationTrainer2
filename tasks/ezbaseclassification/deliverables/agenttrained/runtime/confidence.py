"""Use a verified calibration profile to score issued classifications."""

from dataclasses import dataclass
from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, version
import json
from math import exp, isfinite
from platform import machine

from .confidence_features import BASE_FEATURES, CONTEXT_FEATURES, FEATURES


EVENT = "exact_level_4_given_issued"
SCORE_BACKEND = "pytorch-cpu-float32"
PACKAGES = ("torch", "transformers", "peft", "tokenizers")


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def runtime_identity(*, device, reference, recipe, catalog_sha256, typed_locale):
    if device != "cpu":
        return None
    try:
        dependencies = {name: version(name) for name in PACKAGES}
    except PackageNotFoundError:
        return None
    identity = {
        "backend": SCORE_BACKEND,
        "architecture": machine(),
        "model_revision": reference["revision"],
        "model_files": reference["files"],
        "adapter_files": recipe["checkpoint"]["files"],
        "catalog_sha256": catalog_sha256,
        "retrieval": recipe["retrieval"],
        "rank_margins": recipe["rank_margins"],
        "option_aliases": recipe["catalog_option_aliases_for_unknown_language"],
        "typed_choice_locale": typed_locale,
        "dependencies": dependencies,
    }
    if recipe.get("sold_subject_review") is True:
        identity["sold_subject_review"] = True
    return identity


@dataclass(frozen=True)
class ConfidenceProfile:
    identifier: str
    indices: tuple[int, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    coefficients: tuple[float, ...]
    intercept: float
    standardized_limit: float | None = None
    pasted_supplier_fields: bool = False

    @property
    def requires_context(self):
        return any(index >= len(BASE_FEATURES) for index in self.indices)

    @property
    def requires_inline(self):
        return any(index >= len(BASE_FEATURES) + len(CONTEXT_FEATURES) for index in self.indices)

    @classmethod
    def from_dict(cls, identifier, specification):
        names = specification["feature_order"]
        indices = tuple(FEATURES.index(name) for name in names)
        means, scales, coefficients = (tuple(specification[key]) for key in ("means", "scales", "coefficients"))
        intercept = specification["intercept"]
        limit = specification.get("standardized_limit")
        pasted_supplier_fields = specification.get("pasted_supplier_fields", False)
        if (not indices or len(set(indices)) != len(indices)
                or not len(indices) == len(means) == len(scales) == len(coefficients)
                or any(not isfinite(value) for value in (*means, *scales, *coefficients, intercept))
                or any(value <= 0 for value in scales)
                or limit is not None and (not isfinite(limit) or limit <= 0)
                or type(pasted_supplier_fields) is not bool):
            raise ValueError("Invalid confidence model parameters")
        if not isinstance(identifier, str) or not identifier:
            raise ValueError("Missing confidence profile identifier")
        return cls(identifier, indices, means, scales, coefficients, intercept, limit, pasted_supplier_fields)

    def probability(self, observed):
        standardized = [(observed[index] - mean) / scale
                        for index, mean, scale in zip(self.indices, self.means, self.scales)]
        if not all(isfinite(value) for value in standardized):
            return None
        if self.standardized_limit is not None:
            limit = self.standardized_limit
            standardized = [max(-limit, min(limit, feature)) for feature in standardized]
        value = self.intercept + sum(coefficient * feature for coefficient, feature in zip(self.coefficients, standardized))
        if not isfinite(value):
            return None
        return round(1.0 / (1.0 + exp(-max(-40.0, min(40.0, value)))), 4)


def load_profile(root, descriptor, identity):
    """Disable confidence when the score-producing recipe or artifact differs."""
    if descriptor is None or identity is None:
        return None
    try:
        path = (root / descriptor["path"]).resolve()
        if not path.is_relative_to(root) or checksum(path) != descriptor["sha256"]:
            return None
        artifact = json.loads(path.read_text(encoding="utf-8"))
        files = artifact["files"]
        if (artifact["version"] != 1 or artifact["event"] != EVENT or artifact["runtime"] != identity
                or not isinstance(files, dict) or not files):
            return None
        for name, expected in files.items():
            source = (root / name).resolve()
            if not source.is_relative_to(root) or checksum(source) != expected:
                return None
        return ConfidenceProfile.from_dict(artifact["id"], artifact["profile"])
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        return None
