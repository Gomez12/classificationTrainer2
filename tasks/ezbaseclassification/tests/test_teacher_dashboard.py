"""Protect the dashboard's distinct-leaf counts and eligible-case denominators."""

import json
from collections import Counter
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from framework.methodology.state import digest
from teacher_dashboard import (
    CURRENT_SUPPLIER, SUPPLIER, Coverage, additional_replay_panel, archive_replay_panel, catalog_panel, coverage_changes,
    coverage_history, evidence_reach, numeric_experiment_panel, reach_bar, reviewed_archive_replays, segment_results,
)


class DashboardTests(unittest.TestCase):
    def test_coverage_prefers_exact_counts_and_uses_only_verified_final_receipts(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            task = root / "tasks/ezbaseclassification"
            refs = task / "references"
            refs.mkdir(parents=True)
            manifest = {
                "session": "first", "catalog": "catalog-a", "page": {"path": "coverage.html"},
                "overall": {"official leaves": 20, "independent model exact leaves": 11,
                            "distinct model exact leaves": 15, "distinct model tested leaves": 19},
            }
            (refs / "catalog-coverage-test.manifest.json").write_text(json.dumps(manifest))
            final = root / "final.json"
            final.write_text(json.dumps({
                "catalog": "catalog-a", "coverage": {"paths tested": 20, "distinct exact choices": 18},
                "page": {"path": "final.html"},
            }))
            evidence = {"path": final.name, "sha256": digest(final)}
            archives = {"first": {}, "second": {"catalog_exact_final_published": evidence}}
            measured = coverage_history(task, archives)
            self.assertEqual([(point.exact, delta) for point, delta in coverage_changes(measured)],
                             [(15, None), (18, 3)])
            final.write_text("{}")
            self.assertEqual([point.exact for point in coverage_history(task, archives)], [15])

    def test_coverage_delta_does_not_cross_catalog_versions(self):
        points = [Coverage("first", "a", 2, 5, "a.html"), Coverage("second", "b", 4, 8, "b.html"),
                  Coverage("third", "b", 7, 8, "c.html")]
        self.assertEqual([delta for _, delta in coverage_changes(points)], [None, None, 3])

    def test_latest_coverage_first_with_delta_from_the_preceding_session(self):
        points = [Coverage("first", "a", 2, 5, "a.html"), Coverage("second", "a", 5, 5, "b.html")]
        sessions = {
            "first": {"finished_at": "2026-11-26T10:00:00+00:00"},
            "second": {"finished_at": "2026-11-27T10:00:00+00:00"},
        }
        html = catalog_panel(points, sessions, Path("."))
        self.assertLess(html.index("session-second.html"), html.index("session-first.html"))
        self.assertIn("100,0% · +3", html)

    def test_reach_deduplicates_paths_and_requires_review_and_the_signed_profile_for_current(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            task = root / "tasks/ezbaseclassification"
            journals = task / "experiments/runs"
            journals.mkdir(parents=True)
            selected = {"path": "profile.json", "sha256": "selected-hash"}
            preview = {"id": "selected-id"}

            def receipt(run, rows):
                path = root / f"{run}.jsonl.gz"
                with gzip.open(path, "wt", encoding="utf-8") as stream:
                    stream.writelines(json.dumps(row) + "\n" for row in rows)
                summary = root / f"{run}.json"
                summary.write_text(json.dumps({
                    "catalog": "c", "confidence_profile": preview["id"],
                    "accepted": {"path": path.name, "sha256": digest(path)},
                }))
                return {"path": summary.name, "sha256": digest(summary)}

            current = receipt("current", [
                {"expected": "1/2/3/4", "kind": "abbreviated_source_pair"},
                {"expected": "1/2/3/4", "kind": "abbreviated_source_pair"},
            ])
            earlier = receipt("earlier", [
                {"expected": "1/2/3/4", "kind": "verified_exact"},
                {"expected": "1/2/3/5", "kind": "verified_exact"},
                {"expected": "1/2/3/6", "kind": "provisional_exact"},
            ])
            for run, checksum in [("current", "selected-hash"), ("earlier", "different-hash")]:
                (journals / f"{run}.json").write_text(json.dumps({"inputs": {"profile.json": checksum}}))
            archives = {
                "current": {CURRENT_SUPPLIER: current, "runs": [
                    {"id": "current", "run_status": "completed", "review": {"decision": "retain"}},
                ]},
                "earlier": {SUPPLIER: earlier, "runs": [
                    {"id": "earlier", "run_status": "completed", "review": {"decision": "retain"}},
                ]},
                "unreviewed": {CURRENT_SUPPLIER: current, "runs": [
                    {"id": "current", "run_status": "completed"},
                ]},
            }
            synthetic, supplier, matching = evidence_reach(task, archives, {}, "c", selected, preview)
            self.assertEqual(synthetic.counts(), (0, 0))
            self.assertEqual(supplier.counts(), (1, 1))
            self.assertEqual(matching, {("current", CURRENT_SUPPLIER)})
            chart = reach_bar(supplier, 5)
            self.assertIn("1 (50,0%) met huidige versie", chart)
            self.assertIn("1 (50,0%) alleen eerder getest", chart)
            self.assertIn("40,0% van de catalogus", chart)

    def test_reference_controls_are_excluded_and_eligible_reviews_count_as_misses(self):
        base = {"expected": "1/2/3/4", "fixture_language": "nl-NL", "menu": ["1/2/3/4", "1/2/3/5"],
                "prediction": None, "answer": "A", "reason": {"Code": "ambiguous_product"}}
        rows = [dict(base, prediction=base["expected"]), base, dict(base, expected=None),
                dict(base, answer="B"), dict(base, menu=["1/2/3/5"])]
        branches, languages = segment_results(rows, {"1": "Bevestigingsmaterialen"})
        expected = Counter(exact=1, choice=1, review=1, shortlist=1)
        self.assertEqual(branches, {"Bevestigingsmaterialen": expected})
        self.assertEqual(languages, {"Nederlands": expected})

    def test_archive_replay_uses_the_reviewed_preview_and_eligible_denominator(self):
        with TemporaryDirectory() as folder:
            task = Path(folder)
            journals = task / "experiments/runs"
            journals.mkdir(parents=True)
            selected = {"path": "profile.json", "sha256": "selected-hash"}
            preview = {"id": "preview-id"}
            adapter = {"path": "adapter"}
            receipt = {"path": "replay.json", "sha256": "receipt-hash"}
            replay = {
                "catalog": "a", "pairs": 12, "eligible": 10, "current_exact": 8, "historical_exact": 9,
                "eligible_families": 10, "available_families": 20, "available_exact_paths": 100,
                "eligible_branches": 2, "reviewed_controls": 1, "controls": 2, "receipt": receipt,
            }
            run = {"id": "run", "run_status": "completed", "provenance": receipt, "review": {"decision": "retain"}}
            archive = {"runs": [run], "final": {"archive_replay": replay}}
            journal = journals / "run.json"
            config = {"catalog": "a", "confidence_profile": preview["id"], "adapter": adapter,
                      "inputs": {selected["path"]: selected["sha256"]}}
            journal.write_text(json.dumps(config))
            args = task, {"session": archive}, "a", {"reference_checkpoint": adapter}, selected, preview
            matches = list(reviewed_archive_replays(*args))
            self.assertEqual(matches, [("session", replay)])
            html = archive_replay_panel(*matches[0])
            self.assertIn("80,0%", html)
            self.assertIn("90,0%", html)
            self.assertIn("1 / 2 reviewcontroles", html)
            self.assertIn("50,0% van de productfamilies", html)
            journal.write_text(json.dumps({**config, "inputs": {selected["path"]: "earlier-hash"}}))
            self.assertEqual(list(reviewed_archive_replays(*args)), [])

    def test_supplemental_and_original_supplier_replays_have_separate_denominators(self):
        identity = {"catalog": "a", "checkpoint": {"steps": 912}}
        end = {
            "supplemental_archive_replay": {
                **identity,
                "unfitted": {"current_exact": 6, "historical_exact": 7, "eligible": 8, "pairs": 8, "available": 8},
                "fitted": {"current_exact": 9, "historical_exact": 10, "eligible": 11, "pairs": 11, "available": 30},
            },
            "reviewed_supplier_replay": {
                **identity, "records": 15, "correct": 5, "eligible": 7, "reviewed": 4, "controls": 8,
            },
        }
        archives = {"session": {"final": end}}
        html = additional_replay_panel(archives, "a", identity["checkpoint"])
        self.assertIn("6 / 8", html)
        self.assertIn("11 / 30", html)
        self.assertIn("5 / 7 exacte classificaties", html)
        self.assertIn("4 / 8 terechte reviews", html)
        self.assertEqual(additional_replay_panel(archives, "a", {"steps": 1104}), "")

    def test_numeric_comparison_uses_frozen_group_and_review_denominators(self):
        baseline = {"correct": 5, "eligible": 12, "wrong": 2, "reviewed": 4, "controls": 6, "top_ten": 11}
        suggestions = {"review_with_both_suggestions": 2, "controls": 3}
        confirmation = {
            "arms": {"original": baseline, "previous": baseline, "candidate": {**baseline, "correct": 7}},
            "review_suggestions": dict.fromkeys(("original", "previous", "candidate"), suggestions),
        }
        data = {"locked_settings": {"catalog": "a"}, "confirmation": {"all": confirmation},
                "verified_group_count": 18, "unscored_groups": 2}
        archives = {"comparison": {"final": {"numeric_200_exact_6h": data}}}
        html = numeric_experiment_panel(archives, "a")
        for value in ("18 / 20", "7 / 12", "4 / 6", "11 / 12", "2 / 3", "session-comparison.html"):
            self.assertIn(value, html)
        self.assertEqual(numeric_experiment_panel(archives, "b"), "")


if __name__ == "__main__":
    unittest.main()
