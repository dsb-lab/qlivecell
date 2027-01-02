"""Directed Greedy eligibility, tie and saved-raster regressions."""
from pathlib import Path

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.tracking import tracking


def associations(previous, current, *, dist_th=140., z_th=2., scale=(1., 1.), z_scale=1.):
    labels = [list(range(10, 10 + len(previous))), list(range(50, 50 + len(current)))]
    return tracking.greedy_tracking(labels, [previous, current], scale, dist_th, z_th, z_scale=z_scale)


@pytest.mark.parametrize("lateral_limit", [99., 100., 101.])
@pytest.mark.parametrize("z_offset", [1., 2., 3.])
def test_axial_boundary_independent_of_lateral_limit(lateral_limit, z_offset):
    final, changes = associations([[0., 0., 0.]], [[z_offset, 4., 0.]], dist_th=lateral_limit)
    expected = 10 if z_offset <= 2 else 11
    assert final == [[10], [expected]]
    assert changes == [[[10, 10]], [[50, expected]]]


@pytest.mark.parametrize("limit,expected", [(100., 11), (120., 11), (121., 10)])
def test_eligible_distance_over_100_preserves_strict_lateral_cut(limit, expected):
    final, changes = associations([[0., 0., 0.]], [[2., 120., 0.]], dist_th=limit)
    assert final == [[10], [expected]]
    assert changes[1] == [[50, expected]]


def test_excluded_candidate_cannot_block_eligible_candidate_in_same_row():
    _, changes = associations([[0., 0., 0.]], [[3., 0., 0.], [2., 120., 0.]])
    assert changes[1] == [[51, 10], [50, 11]]


def test_excluded_candidate_cannot_block_eligible_candidate_in_same_column():
    _, changes = associations([[3., 0., 0.], [2., 120., 0.]], [[0., 0., 0.]])
    assert changes[1] == [[50, 11]]


def test_fully_excluded_rows_and_columns_leave_valid_matches_unchanged():
    final, changes = associations([[9., 0., 0.], [0., 0., 0.], [0., 30., 0.]],
                                  [[0., 1., 0.], [20., 0., 0.], [0., 32., 0.]])
    assert final[1] == [11, 12, 13]
    assert changes[1] == [[50, 11], [52, 12], [51, 13]]


def test_equal_eligible_distances_use_first_minima_in_original_order():
    final, changes = associations([[4., 0., 0.], [0., 0., 0.], [0., 0., 0.]],
                                  [[8., 0., 0.], [0., -2., 0.], [0., 2., 0.]])
    assert final[1] == [11, 13, 14]
    assert changes[1] == [[51, 11], [50, 13], [52, 14]]


@pytest.mark.parametrize("case", ["empty_current", "empty_previous", "both_empty"])
def test_empty_observations_keep_identity_allocation(case):
    previous = [] if case != "empty_current" else [[0., 0., 0.]]
    current = [] if case != "empty_previous" else [[0., 0., 0.]]
    final, changes = associations(previous, current)
    expected = {
        "empty_current": ([[10], []], [[[10, 10]], []]),
        "empty_previous": ([[], [1]], [[], [[50, 1]]]),
        "both_empty": ([[], []], [[], []]),
    }
    assert (final, changes) == expected[case]


@pytest.mark.parametrize("limit_offset,matched", [(-1, False), (0, True), (1, True)])
def test_physical_z_equality_and_independent_lateral_axes(limit_offset, matched):
    equality = 2 * .7
    z_limit = np.nextafter(equality, equality + limit_offset) if limit_offset else equality
    # Native X movement 20 × .3 is closer than Y movement 10 × .8.
    final, changes = associations([[0., 0., 0.]], [[2., 20., 0.], [2., 0., 10.]],
                                  scale=(.8, .3), dist_th=7., z_th=z_limit, z_scale=.7)
    assert dict(changes[1])[50] == (10 if matched else 11)
    assert dict(changes[1])[51] == (11 if matched else 12)


@pytest.mark.parametrize("physical", [False, True])
def test_public_tracking_preserves_geometry_and_chooses_allowed_long_link(tmp_path, physical):
    labels = np.zeros((2, 4, 12, 145), dtype=np.uint16)
    labels[0, 0, 3:6, 5:8] = 9
    labels[1, 3, 3:6, 5:8] = 60
    labels[1, 2, 3:6, 134:137] = 90
    source = tmp_path / "source.ome.tif"
    tifffile.imwrite(source, (labels > 0).astype(np.uint16), ome=True, photometric="minisblack",
                     metadata={"axes": "TZYX"})
    original_bytes = source.read_bytes()
    options = {"method": "greedy", "distance_th_units": "um" if physical else "px",
               "distance_th": 150., "z_th_units": "um" if physical else "planes",
               "z_th": 1.5 if physical else 2}
    path = tmp_path / "results"
    tracker = cellSegTrack(source, str(path), tracking_args=options,
                           calibration={"voxel_size_um": (.75, .5, .9)} if physical else None)
    mapping = tracker.import_segmentation(labels, label_scope="stack", axes="TZYX")
    tracker.track()
    path = Path(tracker.path_to_save)
    saved = np.stack([np.load(path / f"{index}.npy") for index in range(2)])
    np.testing.assert_array_equal(saved > 0, labels > 0)
    assert np.unique(saved[labels == 90]).tolist() == [mapping[0][9]]
    assert np.unique(saved[labels == 60]).tolist() != [mapping[0][9]]
    reopened = cellSegTrack(source, str(path))
    reopened.load()
    assert reopened._seg_args["model"] is None
    assert sorted(len(cell.times) for cell in reopened.jitcells) == [1, 2]
    assert source.read_bytes() == original_bytes
