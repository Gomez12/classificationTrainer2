"""Seal the measured confirmed-article retrieval and option evidence policy."""

import ast
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import change_once
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


TASK = ROOT / "tasks/product-classification"
SESSION = "teacher-ten-hour-20261120"
RELEASE = "v0.4.29-confirmed-legacy-evidence-rc.1"


def source_text(name, implementations):
    relative = f"tools/{name}.py"
    path = TASK / relative
    if digest(path) != implementations[relative]:
        raise ValueError(f"The measured source changed: {relative}")
    return path.read_text(encoding="utf-8")


def field_roles(source):
    targets = {"PART_CODE", "FIELD_ROLES"}
    assignments = {node.targets[0].id: ast.get_source_segment(source, node)
                   for node in ast.parse(source).body if isinstance(node, ast.Assign) and len(node.targets) == 1
                   and isinstance(node.targets[0], ast.Name) and node.targets[0].id in targets}
    if assignments.keys() != targets:
        raise ValueError("Cannot recover the measured field roles")
    return ('"""Common field roles used in normalized legacy articles."""\n\n'
            'import re\n\nfrom .product_names import DESCRIPTION_FIELDS, TITLE_FIELDS\n\n'
            + "\n".join(assignments[name] for name in ("PART_CODE", "FIELD_ROLES")) + "\n")


def build():
    archive = read_json(TASK / f"experiments/evaluations/{SESSION}.json")
    validation = next(row for row in archive["rounds"] if row["round"] == 22)
    if validation["status"] != "measured" or not validation.get("teacher_review"):
        raise ValueError("A completed Teacher review is required before sealing the candidate")
    descriptor = validation["standalone_bundle"]
    base = ROOT / descriptor["path"]
    previous = verify(base)
    fingerprint = digest(base / "manifest.json")
    if fingerprint != descriptor["manifest_sha256"]:
        raise ValueError("The selected reference package changed")
    config = read_json(TASK / f"experiments/configs/{SESSION}-22.json")
    if config["arm_policies"]["challenger"] != {
            "retrieval_mode": "legacy_article_confirmed", "legacy_article_options": "confirmed_article"}:
        raise ValueError("Unexpected measured legacy policy")
    checks = config["implementations"]
    with TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
        bundle = Path(temporary) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        fields = field_roles(source_text("sparse_part_review", checks))
        (runtime / "legacy_field_roles.py").write_text(fields, encoding="utf-8")
        search = source_text("legacy_article_search", checks)
        for module in ("product_names", "role_retrieval", "structured_tool_drive", "xml_context_search"):
            search = change_once(search, f"from {module} import", f"from .{module} import")
        search = change_once(search, "from sparse_part_review import", "from .legacy_field_roles import")
        (runtime / "legacy_article_search.py").write_text(search, encoding="utf-8")
        options = change_once(source_text("legacy_article_options", checks), "from legacy_article_search import",
                              "from .legacy_article_search import")
        (runtime / "legacy_article_options.py").write_text(options, encoding="utf-8")
        classifier = runtime / "classifier.py"
        text = change_once(classifier.read_text(), "from .xml_context_search import XMLContextSearch",
                           "from .legacy_article_options import LegacyArticleOptions\n"
                           "from .legacy_article_search import LegacyArticleSearch")
        text = change_once(text, 'self.series_search = XMLContextSearch(self.search, "xml_rank_article_fields")',
                           'self.series_search = LegacyArticleSearch(self.search, "legacy_article_confirmed")')
        text = change_once(text, "                chooser = ArticleContextOptions(self.model) if self.supply_review else self.model\n",
                           "                active_model = self.model\n"
                           "                if self.article_series_review and self.series_search.query(product) is not None:\n"
                           '                    active_model = LegacyArticleOptions(self.model, "confirmed_article")\n'
                           "                    active_model.prepare(product)\n"
                           "                chooser = ArticleContextOptions(active_model) if self.supply_review else active_model\n")
        classifier.write_text(text, encoding="utf-8")
        test = TASK / "experiments/candidates/legacy-scope/test_confirmed_legacy_scope.py"
        shutil.copyfile(test, bundle / "tests" / test.name)
        seal(bundle, {**previous, "release_id": RELEASE, "status": "experimental",
                      "base_release": previous["release_id"], "base_manifest_sha256": fingerprint,
                      "experiment": f"{SESSION}-22", "evaluation": {"session": SESSION, "round": 22,
                                                                     "scope": "Confirmed legacy article evidence"},
                      "artifact_origins": {**previous.get("artifact_origins", {}),
                           "runtime/legacy_field_roles.py": "Measured normalized field role definitions",
                           "runtime/legacy_article_search.py": "tools/legacy_article_search.py",
                           "runtime/legacy_article_options.py": "tools/legacy_article_options.py",
                           "runtime/classifier.py": "Select confirmed legacy product evidence with unchanged fallback",
                           f"tests/{test.name}": test.relative_to(TASK).as_posix()}})
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
