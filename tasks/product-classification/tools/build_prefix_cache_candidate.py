"""Seal the standalone fixed-system-prompt reuse experiment."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import change_once
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


TASK = ROOT / "tasks/product-classification"
SESSION = "teacher-five-minute-20261121"
RELEASE = "v0.4.34-prompt-prefix-cache-rc.1"
GUARDED_RELEASE = "v0.4.35-guarded-prompt-prefix-rc.1"
DECISION_RELEASE = "v0.4.36-decision-aware-prefix-rc.1"
SOURCE = TASK / "tools/prefix_cache_options.py"
TEST = TASK / "experiments/candidates/prompt-prefix/test_prefix_cache.py"


def guard_decisions(text, decision_aware):
    start = text.index("                if self.article_series_review and self.series_search.query(product) is not None:\n"
                       "                    active_model = LegacyArticleOptions(active_model,")
    adjustment = text.index("                if not all(isfinite(score) for score in scores.values()):", start)
    end = text.index("                diagnostics.update(model_seconds=seconds, margin=margin, model_choice=choice)", adjustment)
    choice = "\n".join("    " + line for line in text[adjustment:end].splitlines()) + "\n"
    guarded = (
        "                def choose(model):\n"
        "                    chosen_model = model\n"
        "                    if self.article_series_review and self.series_search.query(product) is not None:\n"
        '                        chosen_model = LegacyArticleOptions(model, "confirmed_article")\n'
        "                        chosen_model.prepare(product)\n"
        "                    chooser = ArticleContextOptions(chosen_model) if self.supply_review else chosen_model\n"
        "                    scores, seconds = chooser.choose(conversation, len(ranked))\n"
        + choice +
        "                    return choice, margin, seconds\n\n"
        "                choice, margin, seconds = choose(active_model)\n"
        "                if prefix_options:\n"
        '                    route = prefix_options.last["route"]\n'
        '                    threshold = self.config["minimum_model_margin"]\n'
        '                    if route in {"hit", "filled"} and (margin < 0.125 or abs(margin - threshold) < 0.125):\n'
        "                        choice, margin, extra = choose(self.model)\n"
        "                        seconds += extra\n"
        '                        diagnostics["prefix_cache"] = {**prefix_options.last, "route": "decision_fallback"}\n'
        "                    else:\n"
        '                        diagnostics["prefix_cache"] = prefix_options.last\n'
    )
    if decision_aware:
        guarded = change_once(guarded, "return choice, margin, seconds",
                               "return choice, margin, scores[choice] - scores[ABSTAIN], seconds")
        guarded = change_once(guarded, "choice, margin, seconds = choose(active_model)",
                               "choice, margin, abstain_gap, seconds = choose(active_model)")
        guarded = change_once(guarded, "choice, margin, extra = choose(self.model)",
                               "choice, margin, _, extra = choose(self.model)")
        guarded = change_once(guarded,
                              '                    if route in {"hit", "filled"} and (margin < 0.125 or abs(margin - threshold) < 0.125):\n',
                              '                    band = 0.125\n'
                              '                    if choice == ABSTAIN:\n'
                              '                        near_decision = margin < band\n'
                              '                    else:\n'
                              '                        near_decision = (abstain_gap < band or abs(margin - threshold) < band\n'
                              '                                         or threshold <= margin < band)\n'
                              '                    if route in {"hit", "filled"} and near_decision:\n')
    return text[:start] + guarded + text[end:]


def build(guarded=False, decision_aware=False):
    archive = read_json(TASK / f"experiments/evaluations/{SESSION}.json")
    number = 12 if decision_aware else 11 if guarded else 10
    run = next(row for row in archive["rounds"] if row["round"] == number)
    if run["status"] != "measured" or not run.get("teacher_review"):
        raise ValueError("Verify the preceding measured Teacher checkpoint")
    reference = run["standalone_bundle"]
    base = ROOT / reference["path"]
    manifest = verify(base)
    fingerprint = digest(base / "manifest.json")
    if fingerprint != reference["manifest_sha256"]:
        raise ValueError("The pinned comparison bundle changed")
    release = DECISION_RELEASE if decision_aware else GUARDED_RELEASE if guarded else RELEASE
    with TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
        bundle = Path(temporary) / release
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copyfile(SOURCE, bundle / "runtime" / SOURCE.name)
        classifier = bundle / "runtime/classifier.py"
        text = change_once(classifier.read_text(), "from .article_context_options import ArticleContextOptions",
                           "from .article_context_options import ArticleContextOptions\n"
                           "from .prefix_cache_options import PrefixCacheOptions")
        text = change_once(text, "        self.model_failed = False\n",
                           "        self.model_failed = False\n        self.prefix_options = None\n")
        text = change_once(text,
                           "                active_model = self.model\n"
                           "                if self.article_series_review and self.series_search.query(product) is not None:\n"
                           '                    active_model = LegacyArticleOptions(self.model, "confirmed_article")\n',
                           "                active_model = self.model\n"
                           '                if self.method == "semantic-fusion" and self.adapter is None and getattr(self.model, "device", None) == "mps":\n'
                           "                    if self.prefix_options is None or self.prefix_options.model is not self.model:\n"
                           "                        self.prefix_options = PrefixCacheOptions(self.model)\n"
                           "                    active_model = self.prefix_options\n"
                           "                prefix_options = active_model if isinstance(active_model, PrefixCacheOptions) else None\n"
                           "                if self.article_series_review and self.series_search.query(product) is not None:\n"
                           '                    active_model = LegacyArticleOptions(active_model, "confirmed_article")\n')
        text = change_once(text, "                scores, seconds = chooser.choose(conversation, len(ranked))\n",
                           "                scores, seconds = chooser.choose(conversation, len(ranked))\n"
                           "                if prefix_options:\n"
                           '                    diagnostics["prefix_cache"] = prefix_options.last\n')
        classifier.write_text(guard_decisions(text, decision_aware) if guarded or decision_aware else text)
        shutil.copyfile(TEST, bundle / "tests" / TEST.name)
        seal(bundle, {**manifest, "release_id": release, "status": "experimental",
                      "base_release": manifest["release_id"], "base_manifest_sha256": fingerprint,
                      "experiment": f"{SESSION}-{number + 1:02}",
                      "evaluation": {"session": SESSION, "scope": "Exact pinned system tokens on an unadapted Apple MPS model",
                                     **({"decision_margin_fallback_band": 0.125} if guarded or decision_aware else {}),
                                     **({"decision_aware": True} if decision_aware else {})},
                      "artifact_origins": {**manifest.get("artifact_origins", {}),
                                           f"runtime/{SOURCE.name}": SOURCE.relative_to(TASK).as_posix(),
                                           "runtime/classifier.py": "Use per-model system prefix on compatible MPS inference",
                                           f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix()}})
        return install(bundle, base.parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--guarded", action="store_true")
    mode.add_argument("--decision-aware", action="store_true")
    args = parser.parse_args()
    print(build(args.guarded, args.decision_aware))
