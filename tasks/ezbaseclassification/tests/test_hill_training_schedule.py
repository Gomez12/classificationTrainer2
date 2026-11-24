"""Verify breadth sequencing and protection for resumable training."""

import unittest

from hill_training_schedule import actual_breadth, breadth_order


def row(identity, family, leaf, *, format_name="supplier-tsv", language="nl-NL"):
    return {
        "id": identity, "group": family, "expected": leaf,
        "format": format_name, "fixture_language": language,
    }


class BreadthScheduleTest(unittest.TestCase):
    def test_new_families_and_leaves_take_priority_over_repeat_shapes(self):
        original = row("already-trained", "1/1/1", "1/1/1/1")
        original["answer"] = "A"
        examples = [
            original,
            row("known-shape", "1/1/1", "1/1/1/1", format_name="supplier-xlsx"),
            row("new-leaf", "1/1/1", "1/1/1/2"),
            row("new-family", "2/2/2", "2/2/2/1"),
        ]
        schedule, counts = breadth_order(iter(examples), 3, [original], set(), 3, 0)
        self.assertEqual([item["id"] for item in schedule], ["new-family", "new-leaf", "known-shape"])
        self.assertEqual(counts["pool_rows"], 4)
        self.assertEqual(counts["planned_new_families"], 1)
        self.assertEqual(counts["planned_new_leaves"], 2)

    def test_review_examples_follow_fixed_proportion(self):
        records = [row(str(i), f"1/1/{i}", f"1/1/{i}/1") for i in range(1, 11)]
        records.append(row("review", "1/1/1", None))
        schedule, counts = breadth_order(iter(records), 14, [], set(), 10, 0.1)
        self.assertEqual(counts["planned_review_controls"], 1)
        self.assertIsNone(schedule[-1]["expected"])

    def test_native_blend_uses_both_views_without_replaying_ids(self):
        records = [row(f"synthetic-{i}", f"1/1/{i}", f"1/1/{i}/1") for i in range(1, 9)]
        records += [
            row(f"native-{i}", f"1/1/{i}", f"1/1/{i}/1")
            | {"training_variant": "native caption corroborated"} for i in range(1, 5)
        ]
        used = dict(records[-1], answer="A")
        schedule, counts = breadth_order(iter(records), 14, [used], set(), 8, 0, 0.25)
        self.assertEqual(counts["planned_native_examples"], 2)
        self.assertEqual(len({item["id"] for item in schedule}), 8)
        self.assertNotIn(used["id"], {item["id"] for item in schedule})

    def test_protected_family_is_rejected_even_if_it_was_already_seen(self):
        example = row("protected", "1/1/1", "1/1/1/1")
        with self.assertRaisesRegex(ValueError, "protected"):
            breadth_order([example], 7, [example], {"1/1/1"}, 1, 0)

    def test_withheld_exact_example_does_not_count_as_positive_exposure(self):
        held = row("withheld", "1/1/1", "1/1/1/1")
        held["answer"] = "X"
        self.assertEqual(actual_breadth([], [held])["new_positive_leaves"], 0)
        self.assertEqual(actual_breadth([], [held])["review_examples_this_run"], 1)
