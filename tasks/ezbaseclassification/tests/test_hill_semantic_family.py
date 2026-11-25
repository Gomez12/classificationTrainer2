"""Keep semantic family scores tied to unique catalog identities."""

import unittest

import numpy as np

from hill_semantic_family_recall import FamilyVectors, normalize


class SemanticFamilyTests(unittest.TestCase):
    def test_translations_share_one_ranked_family_position(self):
        index = FamilyVectors.__new__(FamilyVectors)
        index.positions = np.array([0, 0, 1])
        index.families = np.array(["a/b/c", "a/d/e"])
        index.locales = np.array(["nl", "en", "en"])
        index.centers = {"final": np.zeros(2, dtype=np.float32)}
        index.units = {"final": normalize(np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32))}
        [result] = list(index.ranked("final", np.array([[1, 0]], dtype=np.float32), ["en"], 8))
        self.assertEqual([family for family, _ in result], ["a/b/c", "a/d/e"])
        self.assertAlmostEqual(result[0][1], 1.025)

    def test_rejects_missing_vector_content(self):
        for matrix in (np.array([[0, 0]]), np.array([[1, np.nan]])):
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                normalize(matrix)
