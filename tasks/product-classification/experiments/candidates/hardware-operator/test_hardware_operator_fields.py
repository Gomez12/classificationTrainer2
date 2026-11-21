"""Preserve ordinary rated cylinders and exclude unresolved or digital actuation."""

from unittest import TestCase

from runtime.hardware_operator_fields import supports_mechanical_operation


class HardwareOperatorFieldsTest(TestCase):
    def test_structured_alternatives_are_unresolved(self):
        self.assertFalse(supports_mechanical_operation(
            {"type bediening": ["sleutelbediening dan wel duimknop"]}))

    def test_digital_actuation_does_not_support_a_mechanical_leaf(self):
        for fields in ({"articlename": ["dubbele elektronische cilinder"]},
                       {"bediening": ["contactloze transponder"]}):
            with self.subTest(fields=fields):
                self.assertFalse(supports_mechanical_operation(fields))

    def test_distinct_finish_choices_leave_operation_intact(self):
        self.assertTrue(supports_mechanical_operation(
            {"bediening": ["vaste binnenknop"],
             "afwerking": ["mat brons of donker messing"]}))
