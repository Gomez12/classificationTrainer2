"""Seal the verified trained comparator as an independently executable package."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import change_once
from framework.methodology.state import ROOT, digest, identifier, read_json
from framework.release_management.releases import install, seal, verify


TASK = ROOT / "tasks/product-classification"
STORE = ROOT / ".artifacts/releases/product-classification"
RELEASE = "v0.4.50-learned-review-rc.1"
IMPLEMENTATION = "experiments/candidates/role-comparison/learned_review.py"
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def reviewed_proof(session, number):
    archive = read_json(TASK / "experiments/evaluations" / f"{session}.json")
    result = archive["rounds"][number - 1]
    config = read_json(TASK / "experiments/configs" / f"{session}-{number:02}.json")
    required = {"no_exact_regression", "no_wrong_increase", "no_review_regression", "no_technical_errors",
                "no_unavailable_comparison"}
    if (result["status"] != "measured" or result.get("journal_status") != "completed" or not result.get("teacher_review")
            or set(result["gates"]) != required or not all(result["gates"].values())
            or config["implementations"][IMPLEMENTATION] != digest(TASK / IMPLEMENTATION)):
        raise ValueError("The exact reviewed prototype did not pass its independent quality gates")
    evidence = result["learned_review_runtime"]
    if (evidence["counts"]["paired"] != sum(panel["count"] for panel in config["panels"].values())
            or any(value for name, value in evidence["changes"].items() if name.endswith("_lost"))
            or not any(arms["learned"].get("wrong", 0) < arms["reference"].get("wrong", 0)
                       or arms["learned"].get("control_review", 0) > arms["reference"].get("control_review", 0)
                       or arms["learned"].get("correct", 0) > arms["reference"].get("correct", 0)
                       for arms in evidence["scope"].values())):
        raise ValueError("Candidate packaging requires complete comparisons and a measured independent benefit")
    return config, result


def classifier_source(text):
    text = change_once(text, "from .role_comparison import RoleComparison",
                       "from .learned_review import LearnedReviewRuntime")
    text = change_once(text, "        self.role_comparison = None\n", "        self.learned_review = None\n")
    text = change_once(text, "    def warm(self):\n", "    def warm(self):\n        self.learned_review = None\n")
    text = change_once(text, "    def classify(self, product, requested=\"nl-NL\"):\n",
                       '    def classify(self, product, requested="nl-NL"):\n'
                       "        if self.learned_review is not None:\n"
                       "            return self.learned_review.classify(product, requested)\n")
    text = change_once(
        text,
        '                "ModelVersion": self.reference["id"] if self.method.startswith("semantic") else "none",',
        '                "ModelVersion": (self.manifest["review_adapter"]["model_version"]\n'
        '                                 if self.method == "semantic-fusion" and self.adapter is None\n'
        '                                 else self.reference["id"] if self.method.startswith("semantic") else "none"),',
    )
    text = change_once(
        text,
        """            if self.role_comparison is None or self.role_comparison.search.baseline.lexical is not self.search:
                self.role_comparison = RoleComparison(self)
            return self.role_comparison.choose(product, requested, result, diagnostics, started)
""",
        """            from peft import PeftModel

            adapter = self.manifest["review_adapter"]
            directory = self.bundle / "model/review-adapter"
            verify_local(directory, adapter)
            self.model.model = PeftModel.from_pretrained(self.model.model, directory, local_files_only=True,
                                                         is_trainable=False).eval()
            self.learned_review = LearnedReviewRuntime(self)
            return self.learned_review.comparison.choose(product, requested, result, diagnostics, started)
""",
    )
    return change_once(text, "from .semantic import ", "from .semantic import verify_local, ")


def build(session, number):
    session = identifier(session)
    config, measurement = reviewed_proof(session, number)
    checkpoint = config["paired_review_runtime"]["checkpoint"]
    archive = TASK / "experiments/artifacts/eight-hour-paired-assistant-withholding-v1-step-180"
    description = read_json(archive / "manifest.json")
    if (any(description[key] != checkpoint[key] for key in ("files", "steps", "dataset_sha256"))
            or any(digest(archive / file) != checkpoint["files"][file] for file in ADAPTER_FILES)
            or digest(archive / "LICENSE") != description["license_sha256"]):
        raise ValueError("The archived fitted comparator differs from the measured weights")
    descriptor = measurement["standalone_bundle"]
    base = STORE / identifier(descriptor["release_id"])
    manifest = verify(base)
    fingerprint = digest(base / "manifest.json")
    if (fingerprint != descriptor["manifest_sha256"] or description["model_revision"] != manifest["models"][0]["revision"]
            or description["model"] != manifest["models"][0]["source"]):
        raise ValueError("The candidate and checked fitted base model do not match")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
        bundle = Path(temporary) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        adapter = bundle / "model/review-adapter"
        adapter.mkdir()
        changes = {
            "runtime/learned_review.py": TASK / IMPLEMENTATION,
            **{f"model/review-adapter/{name}": archive / name for name in (*ADAPTER_FILES, "LICENSE")},
        }
        origins = dict(manifest.get("artifact_origins", {}))
        for target, original in changes.items():
            shutil.copyfile(original, bundle / target)
            origins[target] = original.relative_to(TASK).as_posix()
        classifier = bundle / "runtime/classifier.py"
        text = classifier_source(classifier.read_text(encoding="utf-8"))
        compile(text, str(classifier), "exec")
        classifier.write_text(text, encoding="utf-8")
        origins["runtime/classifier.py"] = "Load the packaged comparator on demand for the two-order role and review decision"
        model = manifest["models"][0]
        files = {name: checkpoint["files"][name] for name in ADAPTER_FILES}
        model_version = f'{model["id"]}+review-lora@{files["adapter_model.safetensors"]}'
        seal(bundle, {**manifest, "release_id": RELEASE, "status": "experimental",
                      "base_release": manifest["release_id"], "base_manifest_sha256": fingerprint,
                      "experiment": config["id"], "artifact_origins": origins,
                      "review_adapter": {"files": files, "model_version": model_version, "steps": checkpoint["steps"],
                                         "dataset_sha256": checkpoint["dataset_sha256"],
                                         "training_origin": description["origin"],
                                         "relative_score_margin": config["paired_review_runtime"]["threshold"]},
                      "evaluation": {"session": session, "round": number,
                                     "scope": "Separate provisional DirtyInput and Golden Synthetic confirmation",
                                     "counts": measurement["learned_review_runtime"]["scope"],
                                     "gates": measurement["gates"]}})
        return install(bundle, STORE)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    parser.add_argument("round", type=int)
    options = parser.parse_args()
    print(build(options.session, options.round))
