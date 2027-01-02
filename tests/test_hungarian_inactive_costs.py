"""Inactive Hungarian terms skip computation and leave the cost matrix exact."""

from unittest.mock import patch

import numpy as np
import pytest

from qlivecell.celltrack.core.tracking import hungarian, tracking


def solve(centers, outlines, masks, attributes, weights, *, labels=None, scale=(1., 1.), z_scale=1.):
    labels = [[5], [8, 9]] if labels is None else labels
    # Exercise the historical solver's cost arithmetic directly.
    args = dict(method="hungarian", cost_attributes=attributes, cost_ratios=weights)
    with patch.object(hungarian.Munkres, "compute", autospec=True,
                      side_effect=hungarian.Munkres.compute) as assignment:
        final, changes = tracking.hungarian_tracking(
            labels, centers, outlines, masks, scale, 2., args, z_scale=z_scale,
        )
    return [call.args[1] for call in assignment.call_args_list], final, changes


@pytest.mark.parametrize("attributes,weights", [
    (["distance"], [1.]),
    (["distance", "shape"], [1., 0.]),
    (["volume", "distance", "shape"], [0, 1., -0.]),
])
def test_distance_only_uses_no_masks_or_hausdorff(attributes, weights):
    centers = [[[0., 0., 0.]], [[0., 5., 0.], [0., 0., 4.]]]
    with patch.object(hungarian, "directed_hausdorff", side_effect=AssertionError("unused shape")):
        matrices, final, changes = solve(centers, None, None, attributes, weights, scale=(.8, .4))
    assert matrices == [[[2., 3.2]]]
    assert final == [[5], [5, 6]]
    assert changes[1] == [[8, 5], [9, 6]]


def test_size_only_uses_native_representative_plane_pixel_count():
    masks = [[np.zeros((4, 2))], [np.zeros((5, 2)), np.zeros((4, 2))]]
    with (patch.object(hungarian, "directed_hausdorff", side_effect=AssertionError("unused shape")),
          patch.object(hungarian, "hypot", side_effect=AssertionError("unused lateral distance"))):
        matrices, final, changes = solve(None, None, masks, ["volume"], [1])
    assert matrices == [[[1, 0]]]
    assert type(matrices[0][0][0]) is int
    assert final == [[5], [5, 6]]
    assert changes[1] == [[9, 5], [8, 6]]


def test_shape_only_keeps_directed_raw_outline_geometry():
    outlines = [[np.array([[0, 0]])], [np.array([[0, 0], [100, 0]]), np.array([[2, 0]])]]
    with patch.object(hungarian, "hypot", side_effect=AssertionError("unused lateral distance")):
        matrices, _, changes = solve(None, outlines, None, ["shape"], [1.], scale=(.7, .3))
    assert matrices == [[[0., 2.]]]
    assert changes[1] == [[8, 5], [9, 6]]


@pytest.mark.parametrize("attributes,weights,cost_type", [
    ([], [], int),
    (["distance", "volume", "shape"], [0, 0, 0], float),
    (["volume"], [0], int),
    (["distance"], [0.], int),
    (["shape", "volume"], [-0., np.float32(0)], type(0 + 0 * np.float32(0) + 0. * -0.)),
])
def test_zero_cost_ties_keep_matrix_type_and_assignment(attributes, weights, cost_type):
    labels = [[5, 6], [8, 9]]
    with (patch.object(hungarian, "hypot", side_effect=AssertionError("unused distance")),
          patch.object(hungarian, "directed_hausdorff", side_effect=AssertionError("unused shape"))):
        matrices, final, changes = solve(None, None, None, attributes, weights, labels=labels)
    assert matrices == [[[0, 0], [0, 0]]]
    assert type(matrices[0][0][0]) is cost_type
    assert final == [[5, 6], [5, 6]]
    assert changes[1] == [[8, 5], [9, 6]]


def test_mixed_default_weights_and_axial_penalty_unchanged():
    centers = [[[0., 0., 0.]], [[3., 5., 0.], [0., 4., 0.]]]
    outlines = [[np.array([[0, 0]])], [np.array([[1, 0]]), np.array([[2, 0]])]]
    masks = [[np.zeros((4, 2))], [np.zeros((3, 2)), np.zeros((6, 2))]]
    with patch.object(hungarian, "directed_hausdorff", wraps=hungarian.directed_hausdorff) as hausdorff:
        matrices, _, changes = solve(centers, outlines, masks, ["distance", "volume", "shape"],
                                     [.6, .2, .2], scale=(.8, .5), z_scale=.75)
    assert hausdorff.call_count == 2
    assert matrices == [[[100. * .6 + 1 * .2 + 1. * .2, 2. * .6 + 2 * .2 + 2. * .2]]]
    assert changes[1] == [[9, 5], [8, 6]]


def test_empty_observations_allocate_fresh_ids_without_features():
    labels = [[5], [], [8]]
    centers = [[[0., 0., 0.]], [], [[0., 0., 0.]]]
    matrices, final, changes = solve(centers, None, None, ["distance"], [1.], labels=labels)
    assert matrices == [[[]], []]
    assert final == [[5], [], [6]]
    assert changes == [[[5, 5]], [], [[8, 6]]]
