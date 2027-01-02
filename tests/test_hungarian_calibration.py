from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack import celltrack
from qlivecell.celltrack.core.tracking import hungarian, tracking


def test_hungarian_physical_defaults_and_cost_weights():
    args = tracking.fill_tracking_args({"method": "hungarian"})
    assert args == {"method": "hungarian", "distance_units": "um", "z_th": 2., "z_th_units": "um",
                    "cost_attributes": ["distance", "volume", "shape"], "cost_ratios": [.6, .2, .2]}
    assert tracking.tracking_distances((1.5, .30, .20), args, 4) == ((.30, .20), None, 2., 1.5)


@pytest.mark.parametrize("config,calibration,resolved", [
    ({"distance_units": "px", "z_th_units": "planes"}, (None, None, None), ((1., 1.), None, 2., 1.)),
    ({"z_th_units": "planes"}, (None, .30, .20), ((.30, .20), None, 2., 1.)),
    ({"distance_units": "px"}, (1.5, None, None), ((1., 1.), None, 2., 1.5)),
])
def test_hungarian_physical_and_native_units(config, calibration, resolved):
    args = tracking.fill_tracking_args(dict(config, method="hungarian"))
    assert tracking.tracking_distances(calibration, args, 4) == resolved


@pytest.mark.parametrize("name", ["dist_th", "dist_th_px", "distance_th", "distance_th_units", "z_th_planes"])
def test_hungarian_rejects_superseded_parameters_and_lateral_cutoffs(name):
    with pytest.raises(ValueError, match=f"Unknown hungarian tracking argument '{name}'"):
        tracking.fill_tracking_args({"method": "hungarian", name: 2})


@pytest.mark.parametrize("field,units", [
    ("distance_units", "planes"), ("distance_units", "µm"), ("distance_units", None),
    ("z_th_units", "px"), ("z_th_units", "plane"), ("z_th_units", None),
])
def test_hungarian_rejects_invalid_units(field, units):
    args = tracking.fill_tracking_args({"method": "hungarian", field: units})
    with pytest.raises(ValueError, match=field + " must be"):
        tracking.tracking_distances((1.5, .30, .20), args, 4)


@pytest.mark.parametrize("units", ["um", "planes"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -1, True, "2", None])
def test_hungarian_rejects_invalid_active_threshold(units, value):
    with pytest.raises(ValueError, match="z_th must be (finite|representable as JSON)"):
        args = tracking.fill_tracking_args({"method": "hungarian", "z_th": value, "z_th_units": units})
        tracking.tracking_distances((1.5, .30, .20), args, 4)


def test_hungarian_requires_whole_native_planes():
    args = tracking.fill_tracking_args({"method": "hungarian", "z_th": 1.5, "z_th_units": "planes"})
    with pytest.raises(ValueError, match="whole number"):
        tracking.tracking_distances((None, .30, .20), args, 4)


def test_single_plane_hungarian_needs_no_z_setting_or_spacing():
    args = tracking.fill_tracking_args({"method": "hungarian", "z_th": None, "z_th_units": None})
    assert tracking.tracking_distances((None, .30, .20), args, 1) == ((.30, .20), None, 0., 1.)


def assign(centers, calibration, config, masks=None):
    labels = [[10], list(range(50, 50 + len(centers[1])))]
    point = np.array([[0, 0]], dtype=np.uint16)
    if masks is None:
        masks = [[point], [point] * len(centers[1])]
    args = tracking.fill_tracking_args(dict(config, method="hungarian"))
    scale, _, z, z_scale = tracking.tracking_distances(calibration, args, 4)
    with patch.object(hungarian.Munkres, "compute", autospec=True,
                      side_effect=hungarian.Munkres.compute) as solve:
        final, changes = tracking.hungarian_tracking(
            labels, centers, masks, masks, scale, z, args, z_scale=z_scale,
        )
    return solve.call_args.args[1], final, changes


@pytest.mark.parametrize("attributes,weights,expected", [
    (["shape"], [1.], 2.),
    (["volume"], [1.], 1.),
    (["distance", "volume", "shape"], [0., .2, .2], .6),
])
def test_inactive_distance_skips_displacement_and_calibration(attributes, weights, expected):
    options = {"cost_attributes": attributes, "cost_ratios": weights, "z_th": None}
    masks = [[np.array([[0, 0]])], [np.array([[2, 0], [3, 0]])]]
    with patch.object(hungarian, "hypot", side_effect=AssertionError("inactive displacement")):
        costs, final, changes = assign([[[0, 0, 0]], [[3, 2, 0]]], (None, None, None), options, masks)
    np.testing.assert_allclose(costs, [[expected]])
    assert final == [[10], [10]]
    assert changes == [[[10, 10]], [[50, 10]]]


@pytest.mark.parametrize("units,expected,matched", [
    ("um", [.80, 1.20, .90], 50),
    ("px", [4., 4., 3.], 52),
])
def test_hungarian_lateral_cost_changes_ranking(units, expected, matched):
    centers = [[[0, 0, 0]], [[0, 4, 0], [0, 0, 4], [0, 0, 3]]]
    config = {"distance_units": units, "cost_attributes": ["distance"], "cost_ratios": [1.]}
    costs, final, changes = assign(centers, (1.5, .30, .20), config)
    np.testing.assert_allclose(costs, [expected])
    assert final == [[10], [10, 11, 12]]
    assert dict(changes[1])[matched] == 10


def test_hungarian_cost_is_equal_for_same_physical_displacement():
    config = {"cost_attributes": ["distance"], "cost_ratios": [1.]}
    coarse = assign([[[0, 0, 0]], [[0, 2, 0]]], (1.5, .30, .40), config)
    fine = assign([[[0, 0, 0]], [[0, 4, 0]]], (1.5, .30, .20), config)
    assert coarse == fine == ([[.8]], [[10], [10]], [[[10, 10]], [[50, 10]]])


@pytest.mark.parametrize("planes,spacing,limit,units,cost", [
    (2, 1.5, 2., "um", 100.),
    (2, 1.5, np.nextafter(3., 0.), "um", 100.),
    (2, 1.5, 3., "um", .8),
    (2, 1.5, np.nextafter(3., 4.), "um", .8),
    (0, 1.5, 0., "um", .8),
    (1, 1.5, 0., "um", 100.),
    (2, None, 2, "planes", .8),
    (2, None, 1, "planes", 100.),
    (3, .7, 3 * .7, "um", .8),
])
def test_hungarian_axial_cost_boundary_and_finite_penalty(planes, spacing, limit, units, cost):
    config = {"z_th": limit, "z_th_units": units, "cost_attributes": ["distance"], "cost_ratios": [1.]}
    costs, final, changes = assign([[[0, 0, 0]], [[planes, 4, 0]]], (spacing, .30, .20), config)
    assert costs == [[cost]]
    # Munkres can still match the only candidate when its cost includes the penalty.
    assert final == [[10], [10]]
    assert changes == [[[10, 10]], [[50, 10]]]


@pytest.mark.parametrize("units,matched", [("um", 51), ("px", 52)])
def test_hungarian_physical_and_native_workflows_preserve_geometry(tmp_path, units, matched):
    labels = np.zeros((3, 3, 18, 19), dtype=np.uint16)
    labels[0, 0, 4:6, 4:6] = 11
    labels[1:, 0, 4:6, 8:10] = 51
    labels[1:, 0, 7:9, 4:6] = 52
    images = (labels > 0).astype(np.uint16) * 100
    source = tmp_path / "movie.ome.tif"
    tifffile.imwrite(source, images, ome=True, photometric="minisblack", metadata={"axes": "TZYX"})
    original = source.read_bytes()
    results = tmp_path / "results"
    results.mkdir()
    for t, frame in enumerate(labels):
        np.save(results / f"{t}.npy", frame)
    tracker = cellSegTrack(source, str(results),
                           calibration={"voxel_size_um": (1.5, .30, .20)} if units == "um" else None,
                           tracking_args={"method": "hungarian", "distance_units": units,
                                          "z_th_units": "um" if units == "um" else "planes",
                                          "cost_attributes": ["distance"], "cost_ratios": [1.]})
    with patch.object(celltrack, "tracking_distances", wraps=tracking.tracking_distances) as resolve:
        tracker.track()
        results = Path(tracker.path_to_save)
    assert resolve.call_count == 1
    expected = labels.copy()
    expected[labels == matched] = 11
    expected[labels == 103 - matched] = 12
    np.testing.assert_array_equal(np.stack([np.load(results / f"{t}.npy") for t in range(3)]), expected)
    assert source.read_bytes() == original
