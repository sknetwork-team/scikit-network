#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tests for closeness.py"""

import unittest

import numpy as np

from sknetwork.data import cyclic_digraph, cyclic_graph
from sknetwork.data.test_graphs import *
from sknetwork.ranking.closeness import Closeness


class TestDiffusion(unittest.TestCase):

    def test_params(self):
        with self.assertRaises(ValueError):
            adjacency = test_graph()
            Closeness(method='toto').fit(adjacency)

    def test_parallel(self):
        adjacency = test_graph()
        n = adjacency.shape[0]

        closeness = Closeness(method='approximate')
        scores = closeness.fit_predict(adjacency)
        self.assertEqual(scores.shape, (n,))

    def test_approximate(self):
        # approximation (Eppstein & Wang): average distance to a random subset of nodes
        n = 1000
        adjacency = cyclic_graph(n)
        np.random.seed(0)
        scores = Closeness(method='approximate').fit_predict(adjacency)
        self.assertEqual(scores.shape, (n,))
        scores_exact = Closeness().fit_predict(adjacency)
        self.assertTrue(np.allclose(scores, scores_exact, rtol=0.1))

    def test_directed(self):
        # out-distances: 0 -> (1, 1, 2), 1 -> (1, 2, 3), 3 -> (1, 2, 2)
        adjacency = cyclic_digraph(4).tolil()
        adjacency[0, 2] = 1
        adjacency = adjacency.tocsr()
        scores = Closeness().fit_predict(adjacency)
        self.assertTrue(np.allclose(scores, [3 / 4, 3 / 6, 3 / 6, 3 / 5]))
        np.random.seed(0)
        scores = Closeness(method='approximate', tol=1).fit_predict(adjacency)
        self.assertEqual(scores.shape, (4,))

    def test_disconnected(self):
        adjacency = test_disconnected_graph()
        closeness = Closeness()
        with self.assertRaises(ValueError):
            closeness.fit(adjacency)
