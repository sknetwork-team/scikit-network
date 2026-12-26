#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on March 2019
@author: Thomas Bonald <bonald@enst.fr>
@author: Quentin Lutz <qlutz@enst.fr>
"""

import unittest

import numpy as np
from scipy.cluster.hierarchy import to_tree
from scipy.sparse import csr_matrix

from sknetwork.data import karate_club
from sknetwork.hierarchy import LouvainIteration, Paris, cut_straight
from sknetwork.hierarchy import cut_balanced, aggregate_dendrogram


# noinspection PyMissingOrEmptyDocstring
class TestCuts(unittest.TestCase):

    def setUp(self):
        paris = Paris()
        self.adjacency = karate_club()
        self.dendrogram = paris.fit_transform(self.adjacency)

    def test_cuts(self):
        labels = cut_straight(self.dendrogram)
        self.assertEqual(len(set(labels)), 2)
        labels = cut_straight(self.dendrogram, n_clusters=5)
        self.assertEqual(len(set(labels)), 5)
        labels = cut_balanced(self.dendrogram, 2)
        self.assertEqual(len(set(labels)), 21)
        labels, new_dendrogram = cut_balanced(self.dendrogram, max_cluster_size=4, return_dendrogram=True)
        self.assertEqual(len(set(labels)), 12)
        self.assertTupleEqual(new_dendrogram.shape, (11, 4))
        paris = Paris(reorder=False)
        dendrogram = paris.fit_predict(self.adjacency)
        labels = cut_balanced(dendrogram, 4)
        self.assertEqual(len(set(labels)), 12)

    def test_options(self):
        labels = cut_straight(self.dendrogram, threshold=0.5)
        self.assertEqual(len(set(labels)), 7)
        labels = cut_straight(self.dendrogram, n_clusters=3, threshold=0.5)
        self.assertEqual(len(set(labels)), 3)
        labels = cut_straight(self.dendrogram, sort_clusters=False)
        self.assertEqual(len(set(labels)), 2)
        labels = cut_balanced(self.dendrogram, max_cluster_size=2, sort_clusters=False)
        self.assertEqual(len(set(labels)), 21)
        labels = cut_balanced(self.dendrogram, max_cluster_size=10)
        self.assertEqual(len(set(labels)), 5)

    def test_aggregation_counts(self):
        dendrogram = np.array([[0, 1, 1., 2], [2, 3, 2., 3]])
        for n_clusters, expected in [(1, [3]), (2, [1, 2]), (3, [1, 1, 1])]:
            with self.subTest(n_clusters=n_clusters):
                aggregated, counts = aggregate_dendrogram(
                    dendrogram, n_clusters, return_counts=True
                )
                np.testing.assert_array_equal(counts, expected)
                self.assertEqual(len(aggregated), n_clusters - 1)

    def test_aggregation_louvain_counts(self):
        # Four disconnected edges produce four subtrees of size two.
        adjacency = csr_matrix(np.kron(np.eye(4), [[0, 1], [1, 0]]))
        dendrogram = LouvainIteration().fit_transform(adjacency)
        _, counts = aggregate_dendrogram(dendrogram, 2, return_counts=True)
        np.testing.assert_array_equal(np.sort(counts), [2, 6])
        self.assertEqual(to_tree(dendrogram).get_count(), 8)

    def test_aggregation(self):
        aggregated = aggregate_dendrogram(self.dendrogram, n_clusters=3)
        self.assertEqual(len(aggregated), 2)

        aggregated, counts = aggregate_dendrogram(self.dendrogram, n_clusters=3, return_counts=True)
        self.assertEqual(len(aggregated), 2)
        self.assertEqual(len(counts), 3)

