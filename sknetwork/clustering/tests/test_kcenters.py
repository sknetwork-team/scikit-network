#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for KCenters"""
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from sknetwork.classification import PageRankClassifier
from sknetwork.clustering import KCenters
from sknetwork.data.test_graphs import test_bigraph, test_digraph, test_graph


class TestKCentersClustering(unittest.TestCase):

    def test_kcenters_refinement(self):
        adjacency = sparse.diags([np.ones(5), np.ones(5)], [-1, 1], shape=(6, 6)).tocsr()
        classify = PageRankClassifier.fit_predict
        for max_iter, centers, labels, n_calls in [
                (1, [2, 3], [0, 1, 0, 1, 0, 1], 1),
                (2, [1, 4], [0, 0, 0, 1, 1, 1], 2),
                (20, [1, 4], [0, 0, 0, 1, 1, 1], 3)]:
            with self.subTest(max_iter=max_iter), \
                    patch.object(KCenters, '_init_centers', return_value=np.array([0, 1])), \
                    patch.object(PageRankClassifier, 'fit_predict', autospec=True, side_effect=classify) as classifier:
                kcenters = KCenters(2, n_init=1, max_iter=max_iter).fit(adjacency)
                np.testing.assert_array_equal(kcenters.centers_, centers)
                np.testing.assert_array_equal(kcenters.labels_, labels)
                np.testing.assert_array_equal(kcenters.labels_[kcenters.centers_], np.arange(2))
                self.assertEqual(classifier.call_count, n_calls)

    def test_kcenters_refinement_bipartite(self):
        biadjacency = sparse.csr_matrix([[1, 1, 0, 0], [1, 1, 1, 0], [0, 0, 1, 1]])
        for position, initial, centers in [('row', [0, 2], [1, 2]),
                                           ('col', [3, 6], [3, 5]),
                                           ('both', [0, 6], [1, 2])]:
            with self.subTest(position=position), \
                    patch.object(KCenters, '_init_centers', return_value=np.array(initial)):
                kcenters = KCenters(2, n_init=1, center_position=position).fit(biadjacency)
                np.testing.assert_array_equal(kcenters.centers_, centers)
                np.testing.assert_array_equal(kcenters.labels_row_, [0, 0, 1])
                np.testing.assert_array_equal(kcenters.labels_col_, [0, 0, 1, 1])
                if position == 'row':
                    np.testing.assert_array_equal(kcenters.centers_row_, centers)
                elif position == 'col':
                    np.testing.assert_array_equal(kcenters.centers_col_, np.array(centers) - 3)

    def test_kcenters_missing_cluster(self):
        # The increasing edge weights and final self-loop leave cluster 0 empty.
        adjacency = np.zeros((13, 13))
        for node in range(12):
            adjacency[node, node + 1] = adjacency[node + 1, node] = 100. ** node
        adjacency[-1, -1] = 100. ** 13
        initial = np.array([10, 0, 11])
        with patch.object(KCenters, '_init_centers', return_value=initial):
            kcenters = KCenters(3, n_init=1).fit(sparse.csr_matrix(adjacency))
        np.testing.assert_array_equal(kcenters.labels_, [1] * 11 + [2] * 2)
        np.testing.assert_array_equal(kcenters.centers_, initial)

    def test_kcenters_ineligible_center(self):
        # Cluster 0 contains a column node but no eligible row node.
        adjacency = np.zeros((14, 14))
        for node in range(13):
            adjacency[node, node + 1] = adjacency[node + 1, node] = 100. ** node
        biadjacency = sparse.csr_matrix(adjacency[::2, 1::2])
        initial = np.array([5, 0, 6])
        for max_iter in [1, 20]:
            with self.subTest(max_iter=max_iter), \
                    patch.object(KCenters, '_init_centers', return_value=initial):
                kcenters = KCenters(3, n_init=1, max_iter=max_iter, center_position='row')
                kcenters.fit(biadjacency, force_bipartite=True)
                np.testing.assert_array_equal(kcenters.labels_row_, [1] * 6 + [2])
                np.testing.assert_array_equal(kcenters.labels_col_, [1] * 5 + [0, 2])
                np.testing.assert_array_equal(kcenters.centers_, initial)
                np.testing.assert_array_equal(kcenters.centers_row_, initial)

    def test_kcenters(self):
        # Test undirected graph
        n_clusters = 2
        adjacency = test_graph()
        n_row = adjacency.shape[0]
        kcenters = KCenters(n_clusters=n_clusters)
        labels = kcenters.fit_predict(adjacency)
        self.assertEqual(len(labels), n_row)
        self.assertEqual(len(set(labels)), n_clusters)

        # Test directed graph
        n_clusters = 3
        adjacency = test_digraph()
        n_row = adjacency.shape[0]
        kcenters = KCenters(n_clusters=n_clusters, directed=True)
        labels = kcenters.fit_predict(adjacency)
        self.assertEqual(len(labels), n_row)
        self.assertEqual(len(set(labels)), n_clusters)

        # Test bipartite graph
        n_clusters = 2
        biadjacency = test_bigraph()
        n_row, n_col = biadjacency.shape
        kcenters = KCenters(n_clusters=n_clusters)
        kcenters.fit(biadjacency)
        labels = kcenters.labels_
        self.assertEqual(len(kcenters.labels_row_), n_row)
        self.assertEqual(len(kcenters.labels_col_), n_col)
        self.assertEqual(len(set(labels)), n_clusters)

    def test_kcenters_error(self):
        # Test value errors
        adjacency = test_graph()
        biadjacency = test_bigraph()

        # test n_clusters error
        kcenters = KCenters(n_clusters=1)
        with self.assertRaises(ValueError):
            kcenters.fit(adjacency)

        # test n_init error
        kcenters = KCenters(n_clusters=2, n_init=0)
        with self.assertRaises(ValueError):
            kcenters.fit(adjacency)

        # test center_position error
        kcenters = KCenters(n_clusters=2, center_position="other")
        with self.assertRaises(ValueError):
            kcenters.fit(biadjacency)
