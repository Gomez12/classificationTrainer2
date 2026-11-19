"""Build a sealed EZ-base candidate with corroborated cross-language standards."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import ROOT, TASK, change_once
from build_title_candidate import build as build_title
from framework.methodology.state import digest, read_json
from framework.release_management.releases import install, seal, verify


RELEASE = "v0.4.7-standard-rc.1"
SESSION = "teacher-retrieval-20261119"
RUN = f"{SESSION}-19"
TEST = TASK / "experiments/candidates/standard-evidence/test_standard_evidence.py"


def bundle_source(path, dependencies):
    text = path.read_text()
    for dependency in dependencies:
        text = change_once(text, f"from {dependency} import ", f"from .{dependency} import ")
    return text


def build():
    config = read_json(TASK / "experiments/configs" / f"{RUN}.json")
    paths = [TASK / "tools" / name for name in ("standard_evidence.py", "technical_retrieval.py")]
    for source in paths:
        if digest(source) != config["implementations"][source.relative_to(TASK).as_posix()]:
            raise ValueError(f"Implementation differs from {RUN}: {source.name}")
    base = build_title()
    manifest = verify(base)
    with TemporaryDirectory(dir=ROOT / ".artifacts") as scratch:
        bundle = Path(scratch) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        for name, dependencies in (("direct_title.py", ("product_names",)), ("product_names.py", ())):
            if (runtime / name).read_text() != bundle_source(TASK / "tools" / name, dependencies):
                raise ValueError(f"The sealed dependency differs from the tested source: {name}")
        for source, dependencies in zip(paths, (("direct_title", "product_names", "technical_retrieval"),
                                                ("product_names",)), strict=True):
            (runtime / source.name).write_text(bundle_source(source, dependencies))
        classifier = runtime / "classifier.py"
        text = change_once(classifier.read_text(), "from .direct_title import DirectTitle\n",
                           "from .direct_title import DirectTitle\nfrom .standard_evidence import StandardEvidence\n")
        anchor = '        self.direct_title = DirectTitle(self.catalog) if self.method == "semantic-fusion" else None\n'
        text = change_once(text, anchor, anchor +
                           '        self.standard_evidence = StandardEvidence(self.catalog) if self.method == "semantic-fusion" else None\n')
        resolver = '                ("title", lambda: self.direct_title.choose(product)),\n'
        classifier.write_text(change_once(text, resolver,
                              '                ("standard", lambda: self.standard_evidence.choose(product)),\n' + resolver))
        shutil.copy2(TEST, bundle / "tests")
        readme = bundle / "README.md"
        readme.write_text("# Experimental corroborated standard recognition\n\n"
                          "An exact catalog title and a separate sold-article description must corroborate the same standard, "
                          "product role, and explicitly recognized material or finish. Existing model and validation paths "
                          "handle the remaining inputs. See the published evaluation for the measured scope.\n\n" + readme.read_text())
        descriptor = {
            **manifest, "release_id": RELEASE, "status": "experimental",
            "base_release": manifest["release_id"], "base_manifest_sha256": digest(base / "manifest.json"),
            "experiment": RUN, "evaluation": {"scope": "Direct standard evidence and multilingual regression", "session": SESSION},
            "artifact_origins": {**manifest.get("artifact_origins", {}),
                **{f"runtime/{source.name}": source.relative_to(TASK).as_posix() for source in paths},
                "runtime/classifier.py": "Sealed title classifier with a corroborated standard route",
                f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix()},
        }
        seal(bundle, descriptor)
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
