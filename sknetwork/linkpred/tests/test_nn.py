#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for link prediction by nearest neighbors"""
import unittest

from sknetwork.linkpred import NNLinker
from sknetwork.data.test_graphs import *
from sknetwork.embedding import Spectral
from sknetwork.linalg import normalize
from sknetwork.utils import get_degrees


class TestNNLinker(unittest.TestCase):

    def test_link_prediction(self):
        for input_matrix in [test_graph(), test_digraph(), test_bigraph()]:
            n_neighbors = 3
            threshold = 0.5
            algo = NNLinker(n_neighbors=n_neighbors, threshold=threshold)
            links = algo.fit_predict(input_matrix)
            self.assertTrue(links.shape == input_matrix.shape)
            self.assertTrue(np.all(get_degrees(links) <= n_neighbors))
            self.assertTrue(np.all(links.data >= threshold))

            algo = NNLinker(n_neighbors=n_neighbors, embedding_method=Spectral(5))
            links = algo.fit_predict(input_matrix)
            self.assertTrue(links.shape == input_matrix.shape)

    def test_all_neighbors(self):
        adjacency = test_graph()
        n = adjacency.shape[0]
        threshold = 0.2
        embedding = normalize(adjacency, p=2)
        similarities = embedding.dot(embedding.T).toarray()
        similarities[similarities < threshold] = 0

        links = NNLinker(n_neighbors=None, threshold=threshold).fit_predict(adjacency)
        self.assertTrue(links.shape == (n, n))
        self.assertTrue(np.allclose(links.toarray(), similarities))

        index = np.array([0, 2])
        links = NNLinker(n_neighbors=None, threshold=threshold).fit_predict(adjacency, index=index)
        self.assertTrue(np.allclose(links[index].toarray(), similarities[index]))
        self.assertTrue(links.nnz == np.count_nonzero(similarities[index]))

        biadjacency = test_bigraph()
        links = NNLinker(n_neighbors=None, embedding_method=Spectral(3)).fit_predict(biadjacency)
        self.assertTrue(links.shape == biadjacency.shape)
