"""Verify exact cross-Z profile values against the retained dense calculation."""

import numpy as np
import pytest

from qlivecell.celltrack.core.segmentation import segmentation_tools as tools


def dense_means(stack, labels, masks, full, relative, neighborhood):
    means = []
    for matrix in tools.compute_planes_overlap(stack, labels, masks, full, relative):
        means.append([])
        for i in range(matrix.shape[0]):
            value = 0.0
            count = 0
            for j in range(np.maximum(i - neighborhood, 0), np.minimum(i + neighborhood + 1, len(matrix))):
                if j != i:
                    value += matrix[i, j]
                    count += 1
            means[-1].append(value / count if count else 0.0)
    return means


@pytest.mark.parametrize("full", [True, False])
@pytest.mark.parametrize("relative", [True, False])
@pytest.mark.parametrize("neighborhood", [-1, 0, 1, 2, np.int32(5), 35])
def test_band_matches_dense_binary64_in_first_seen_order(full, relative, neighborhood):
    stack = np.zeros((15, 20, 32), dtype=np.uint16)
    labels, masks = [], []
    for z in range(len(stack)):
        start = z % 4
        labels.append([9, 2] if z % 2 == 0 else [2, 9])
        masks.append([
            np.array([(x, 5) for x in range(start, start + 7 + z % 6)], dtype=np.uint16),
            np.array([(x, 7) for x in range(start, start + 9 + z % 4)], dtype=np.uint16),
        ])
        if z % 2:
            masks[-1].reverse()
    labels[3] = masks[3] = []
    labels[4].append(17)
    masks[4].append(np.array([(5, 6)], dtype=np.uint16))
    original = [[mask.copy() for mask in plane] for plane in masks]
    expected = dense_means(stack, labels, masks, full, relative, neighborhood)
    observed = tools.compute_overlap_measure(stack, labels, masks, full, relative, neighborhood)
    assert [len(row) for row in observed] == [14, 14, 1]
    for actual, reference in zip(observed, expected):
        assert [type(value) for value in actual] == [type(value) for value in reference]
        np.testing.assert_array_equal(np.array(actual).view(np.uint64), np.array(reference).view(np.uint64))
    for actual, reference in zip(masks, original):
        for mask, before in zip(actual, reference):
            np.testing.assert_array_equal(mask, before, strict=True)


@pytest.mark.parametrize("full", [True, False])
@pytest.mark.parametrize("window", [0, 2, 20])
def test_only_consumed_unique_pairs_are_intersected(monkeypatch, full, window):
    stack = np.zeros((9, 18, 19), dtype=np.uint16)
    labels = [[1] for _ in stack]
    masks = [[np.array([(5, z), (6, z)], dtype=np.uint16)] for z in range(len(stack))]
    original_overlap = tools.compute_overlap
    calls = []

    def overlap(relative, first, second):
        calls.append((int(first[0, 1]), int(second[0, 1])))
        return original_overlap(relative, first, second)

    def unused_matrix(*args):
        pytest.fail("The profile allocated the old full matrix.")

    monkeypatch.setattr(tools, "compute_overlap", overlap)
    monkeypatch.setattr(tools, "compute_planes_overlap", unused_matrix)
    actual = tools.compute_overlap_measure(stack, labels, masks, full, False, window)
    forward = [(i, j) for i in range(len(stack)) for j in range(i + 1, min(i + window + 1, len(stack)))]
    expected = forward if full else [(j, i) for i, j in forward]
    assert sorted(calls) == sorted(expected)
    assert actual == [[0.0] * len(stack)]


def test_triangular_zeros_contribute_to_the_denominator():
    stack = np.zeros((3, 5, 6), dtype=np.uint16)
    labels = [[1], [1], [1]]
    mask = np.array([(1, 2), (1, 3)], dtype=np.uint16)
    masks = [[mask], [mask], [mask]]
    assert tools.compute_overlap_measure(stack, labels, masks, True, False, 2) == [[100., 100., 100.]]
    assert tools.compute_overlap_measure(stack, labels, masks, False, False, 2) == [[0., 50., 100.]]


@pytest.mark.parametrize("shape", [(0, 3, 5), (1, 3, 5), (7, 3, 5)])
def test_empty_observations_produce_no_profiles(shape):
    stack = np.empty(shape, dtype=np.uint16)
    empty = [[] for _ in stack]
    assert tools.compute_overlap_measure(stack, empty, empty, True, True, 2) == []


@pytest.mark.parametrize("full", [True, False])
def test_same_plane_duplicate_label_retains_the_legacy_zero(full):
    stack = np.zeros((2, 5, 6), dtype=np.uint16)
    labels = [[1, 1], [1]]
    mask = np.array([(3, 4)], dtype=np.uint16)
    masks = [[mask, mask], [mask]]
    result = tools.compute_overlap_measure(stack, labels, masks, full, False, 2)
    assert result == dense_means(stack, labels, masks, full, False, 2)
    expected = [[50., 50., 100.]] if full else [[0., 0., 100.]]
    assert result == expected


def test_mixed_mask_dtypes_use_original_direction():
    stack = np.zeros((2, 5, 6), dtype=np.uint16)
    labels = [[1], [1]]
    masks = [[np.array([(1, 2)], dtype=np.uint16)], [np.array([(1, 2)], dtype=np.int16)]]
    assert tools.compute_overlap_measure(stack, labels, masks, True, False, 1) == dense_means(
        stack, labels, masks, True, False, 1,
    )
