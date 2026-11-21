"""Exercise operation alternatives without blocking a distinct packaging choice."""

from unittest import TestCase

from runtime.hardware_operator_choice import competing_operators


class HardwareOperatorChoiceTest(TestCase):
    def test_alternative_thumb_turn_or_key_requires_review(self):
        for text in (
            "met binnenknop dan wel tweede werkende sleutelzijde",
            "met sleutelbediening of duimknop",
            "een cilinder met knopbediening ofwel met een sleutelopening",
        ):
            with self.subTest(text=text):
                self.assertTrue(competing_operators(text))

    def test_opposite_sides_are_not_alternative_configurations(self):
        for text in (
            "draaiknop aan de binnenzijde en een sleutelopening buiten",
            "kleur zilver of messing; binnenknop vast gemonteerd",
            "met vaste knop. levering met een of twee sleutels.",
        ):
            with self.subTest(text=text):
                self.assertFalse(competing_operators(text))
