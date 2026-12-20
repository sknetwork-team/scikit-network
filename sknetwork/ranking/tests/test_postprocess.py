#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tests for postprocessing"""

import unittest

import numpy as np

from sknetwork.ranking.postprocess import top_k


class TestPostprocessing(unittest.TestCase):

    def test_top_k(self):
        scores = np.arange(10)
        index = top_k(scores, 3)
        self.assertTrue(set(index) == {7, 8, 9})
        index = top_k(scores, 10)
        self.assertTrue(len(index) == 10)
        index = top_k(scores, 20)
        self.assertTrue(len(index) == 10)
        scores = [3, 1, 6, 2]
        index = top_k(scores, 2)
        self.assertTrue(set(index) == {0, 2})
        index = top_k(scores, 2, sort=True)
        self.assertTrue(list(index) == [2, 0])

    def test_top_k_unsorted_all_scores(self):
        scores = [3, 1, 6, 2]
        for k in (len(scores), len(scores) + 1):
            with self.subTest(k=k):
                index = top_k(scores, k, sort=False)
                np.testing.assert_array_equal(index, [0, 1, 2, 3])
