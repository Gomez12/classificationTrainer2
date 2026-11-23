"""Seal the confirmed position-balanced comparison as an independent candidate."""

from collections import Counter, defaultdict
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import change_once
from framework.methodology.state import ROOT, digest, identifier, read_json
from framework.release_management.releases import install, seal, verify


TASK = ROOT / "tasks/product-classification"
STORE = ROOT / ".artifacts/releases/product-classification"
RELEASE = "v0.4.49-position-balanced-rc.2"
SOURCE = TASK / "experiments/candidates/role-comparison"
SIGNATURE = '    def classify(self, product, requested="nl-NL"):\n'
ENTRYPOINT = '''    def classify(self, product, requested="nl-NL"):
        started = perf_counter()
        result, diagnostics = self._classify(product, requested)
        if (self.method != "semantic-fusion" or self.adapter is not None or not hasattr(self.model, "tokenizer")
                or diagnostics["model_seconds"] is None):
            return result, diagnostics
        try:
            if self.role_comparison is None or self.role_comparison.search.baseline.lexical is not self.search:
                self.role_comparison = RoleComparison(self)
            return self.role_comparison.choose(product, requested, result, diagnostics, started)
        except (ValueError, RuntimeError) as error:
            print(f"Local role comparison unavailable ({type(error).__name__})", file=sys.stderr)
            return result, {**diagnostics, "seconds": perf_counter() - started,
                            "role_comparison": {"unavailable": True}}

    def _classify(self, product, requested, search_override=None):
'''


def checked_confirmation(session, number):
    journal = TASK / "experiments/evaluations" / f"{session}.json"
    archive = read_json(journal)
    result = next(row for row in archive["rounds"] if row["round"] == number)
    record = TASK / "experiments/configs" / f"{session}-{number:02}.json"
    spec = read_json(record)
    controls = spec["pair_adjudication"]
    previous = read_json(record.parent / f"{session}-{controls['source_round']:02}.json")
    locked = previous["predeclared_adjudication"]
    if (result["status"] != "measured" or not result.get("teacher_review")
            or locked["method"] != "order_balanced" or not controls["balance_positions"]
            or controls["neutral_control"] or locked["minimum_gap"] != "sealed_runtime_policy"
            or any(locked[key] != controls[key] for key in ("prompt", "answer_prefix"))
            or controls["answer_prefix"] != "Selected option:"
            or locked["prompt"]["sha256"] != digest(SOURCE / "compare-two-options.md")):
        raise ValueError("A reviewed and pinned confirmation is required to create this candidate")
    tests = defaultdict(lambda: defaultdict(Counter))
    for panel, statistics in result["pair_adjudication"]["by_panel"].items():
        scope = "native" if "native_review" in spec["panels"][panel] else "synthetic"
        for arm in ("reference", "order_balanced"):
            tests[scope][arm].update(statistics[arm])
    if set(tests) != {"native", "synthetic"}:
        raise ValueError("Both confirmation cohorts must be complete")
    gained = 0
    for comparison in tests.values():
        before, after = comparison["reference"], comparison["order_balanced"]
        if (before["cases"] != after["cases"] or before["eligible"] != after["eligible"]
                or before["correct"] > after["correct"] or before["wrong"] < after["wrong"]
                or before["control_review"] > after["control_review"] or after["technical_errors"]):
            raise ValueError("The frozen candidate did not meet the predeclared quality requirements")
        gained += after["correct"] - before["correct"]
    if gained <= 0:
        raise ValueError("An exact improvement is required by the candidate experiment")
    return spec, tests


def classifier_source(text):
    text = change_once(text, "from .prefix_cache_options import PrefixCacheOptions",
                       "from .prefix_cache_options import PrefixCacheOptions\nfrom .role_comparison import RoleComparison")
    text = change_once(text, "        self.prefix_options = None\n",
                       "        self.prefix_options = None\n        self.role_comparison = None\n")
    text = change_once(text, SIGNATURE, ENTRYPOINT)
    text = change_once(text, '        if self.search is not None or self.method == "lexical-v2":\n',
                       '        series_search = self.series_search if search_override is None else search_override\n'
                       '        if self.search is not None or self.method == "lexical-v2":\n')
    text = change_once(
        text, """                if self.series_search is None or self.series_search.baseline.lexical is not self.search:
                    self.series_search = MachineFunctionSearch(self.catalog, self.search)
                ranked = self.series_search.retrieve_product(product, limit)
""",
        """                if series_search is None or series_search.baseline.lexical is not self.search:
                    series_search = self.series_search = MachineFunctionSearch(self.catalog, self.search)
                ranked = series_search.retrieve_product(product, limit)
""")
    for original, local in (
        ("self.series_search.query(product)", "series_search.query(product)"),
        ("isinstance(self.series_search, MachineFunctionSearch)", "isinstance(series_search, MachineFunctionSearch)"),
        ("self.series_search.supported_leaf(product)", "series_search.supported_leaf(product)"),
    ):
        text = change_once(text, original, local)
    return text


def build(session, number):
    session = identifier(session)
    config, tests = checked_confirmation(session, number)
    base = STORE / identifier(config["bundle"])
    manifest = verify(base)
    fingerprint = digest(base / "manifest.json")
    if fingerprint != config["reference"]["manifest_sha256"]:
        raise ValueError("The original classifier differs from the resolved evidence")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
        bundle = Path(temporary) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        origins = dict(manifest.get("artifact_origins", {}))
        scopes = {
            "runtime/position_balanced.py": SOURCE / "position_balanced.py",
            "runtime/role_comparison.py": SOURCE / "role_comparison.py",
            "instructions/compare-two-options.md": SOURCE / "compare-two-options.md",
            "tests/test_position_balanced.py": SOURCE / "test_position_balanced.py",
        }
        for destination, source in scopes.items():
            shutil.copyfile(source, bundle / destination)
            origins[destination] = source.relative_to(TASK).as_posix()
        role = TASK / "tools/role_expansion_search.py"
        (bundle / "runtime/role_expansion_search.py").write_text(
            change_once(role.read_text(), "from role_retrieval import", "from .role_retrieval import"))
        origins["runtime/role_expansion_search.py"] = role.relative_to(TASK).as_posix()
        runtime = bundle / "runtime/classifier.py"
        rewritten = classifier_source(runtime.read_text())
        compile(rewritten, str(runtime), "exec")
        runtime.write_text(rewritten, encoding="utf-8")
        origins["runtime/classifier.py"] = "Retain the base result unless the confirmed pair comparison supports replacement"
        seal(bundle, {**manifest, "release_id": RELEASE, "status": "experimental",
                      "base_release": manifest["release_id"], "base_manifest_sha256": fingerprint,
                      "experiment": config["id"], "artifact_origins": origins,
                      "evaluation": {"session": session, "round": number, "confirmation": tests,
                                     "scope": "New masked DirtyInput and frozen Golden Synthetic results"}})
        return install(bundle, STORE)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    parser.add_argument("round", type=int)
    args = parser.parse_args()
    print(build(args.session, args.round))
