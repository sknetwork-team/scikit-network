"""Tests for macro F1 over the labels of valid samples."""

import numpy as np
import pytest

from sknetwork.classification import get_average_f1_score


@pytest.mark.parametrize('dtype_true,dtype_pred', [
    (np.int64, np.int64),
    (np.uint32, np.uint32),
    (np.int64, np.uint64),
])
def test_macro_f1_nonconsecutive_labels(dtype_true, dtype_pred):
    labels_true = np.array([0, 2], dtype=dtype_true)
    labels_pred = np.array([0, 2], dtype=dtype_pred)
    assert get_average_f1_score(labels_true, labels_pred) == 1


@pytest.mark.parametrize('labels_true,labels_pred,expected', [
    ([0, 1], [0, 1], 1),
    ([0, 1, 2], [0, 1, -1], 1),
    ([0, 1, -1], [0, 1, 2], 1),
    ([0, 0], [0, 2], 1 / 3),
    ([0, 2], [0, 0], 1 / 3),
])
def test_macro_f1_observed_labels(labels_true, labels_pred, expected):
    score = get_average_f1_score(np.array(labels_true), np.array(labels_pred),
                                 average='macro')
    assert score == pytest.approx(expected)


def test_macro_f1_without_valid_samples():
    with pytest.raises(ValueError, match='No sample'):
        get_average_f1_score(np.array([0, -1]), np.array([-1, 1]))
