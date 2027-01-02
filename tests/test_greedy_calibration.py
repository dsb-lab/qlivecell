from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack import celltrack
from qlivecell.celltrack.core.tracking.tracking import (
    fill_tracking_args,
    greedy_tracking,
    tracking_distances,
)


def test_greedy_physical_defaults_and_explicit_native_mode():
    args = fill_tracking_args({"method": "greedy"})
    assert args == {"method": "greedy", "distance_th": 7.5, "distance_th_units": "um",
                    "z_th": 2., "z_th_units": "um"}
    assert tracking_distances((1.5, .30, .20), args, 4) == ((.30, .20), 7.5, 2., 1.5)
    args.update(distance_th=30., distance_th_units="px", z_th=2, z_th_units="planes")
    assert tracking_distances((None, None, None), args, 4) == ((1., 1.), 30., 2., 1.)


@pytest.mark.parametrize("config,calibration,resolved", [
    ({"z_th_units": "planes"}, (None, .30, .20), ((.30, .20), 7.5, 2., 1.)),
    ({"distance_th_units": "px"}, (1.5, None, None), ((1., 1.), 7.5, 2., 1.5)),
])
def test_greedy_lateral_and_axial_units_are_independent(config, calibration, resolved):
    args = fill_tracking_args(dict(config, method="greedy"))
    assert tracking_distances(calibration, args, 4) == resolved


@pytest.mark.parametrize("old_name", [
    "dist_th", "dist_th_px", "distance_th_um", "distance_th_px", "z_th_um", "z_th_planes",
])
def test_obsolete_greedy_parameters_are_rejected(old_name):
    with pytest.raises(ValueError, match=f"Unknown greedy tracking argument '{old_name}'"):
        fill_tracking_args({"method": "greedy", old_name: 2})


@pytest.mark.parametrize("calibration,message", [
    ((1.5, .30, None), r'requires X and Y.*voxel_size_um.*distance_th_units="px"'),
    ((None, .30, .20), r'requires Z spacing.*voxel_size_um.*z_th_units="planes"'),
    ((None, None, None), "requires X and Y"),
])
def test_greedy_rejects_missing_active_calibration(calibration, message):
    args = fill_tracking_args({"method": "greedy"})
    with pytest.raises(ValueError, match=message):
        tracking_distances(calibration, args, 4)


@pytest.mark.parametrize("field,units", [
    ("distance_th_units", "planes"), ("distance_th_units", "µm"),
    ("distance_th_units", None), ("z_th_units", "px"),
    ("z_th_units", "plane"), ("z_th_units", None),
])
def test_greedy_rejects_invalid_units(field, units):
    args = fill_tracking_args({"method": "greedy", field: units})
    with pytest.raises(ValueError, match=field + " must be"):
        tracking_distances((1.5, .30, .20), args, 4)


@pytest.mark.parametrize("field,units", [
    ("distance_th", "um"), ("distance_th", "px"), ("z_th", "um"), ("z_th", "planes"),
])
@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -1, True, "2", None])
def test_greedy_rejects_invalid_selected_thresholds(field, units, invalid):
    with pytest.raises(ValueError, match=field + " must be (finite|representable as JSON)"):
        args = fill_tracking_args({"method": "greedy", field: invalid, field + "_units": units})
        tracking_distances((1.5, .30, .20), args, 4)


@pytest.mark.parametrize("units", ["um", "px"])
def test_zero_lateral_threshold_is_rejected(units):
    args = fill_tracking_args({"method": "greedy", "distance_th": 0., "distance_th_units": units})
    with pytest.raises(ValueError, match="distance_th must be finite and positive"):
        tracking_distances((1.5, .30, .20), args, 4)


def test_fractional_plane_threshold_is_rejected():
    args = fill_tracking_args({"method": "greedy", "z_th": 1.5, "z_th_units": "planes"})
    with pytest.raises(ValueError, match="whole number"):
        tracking_distances((None, .30, .20), args, 4)


def test_single_plane_greedy_needs_no_z_setting_or_spacing():
    args = fill_tracking_args({"method": "greedy"})
    assert tracking_distances((None, .30, .20), args, 1) == ((.30, .20), 7.5, 0., 1.)
    args.update(z_th=None, z_th_units=None)
    assert tracking_distances((None, .30, .20), args, 1) == ((.30, .20), 7.5, 0., 1.)


@pytest.mark.parametrize("center,spacing,limit,expected", [
    ([0, 4, 0], (.30, .20), np.nextafter(.80, 1.), 10),
    ([0, 4, 0], (.30, .20), .80, 11),
    ([0, 4, 0], (.30, .20), np.nextafter(.80, 0.), 11),
    ([0, 0, 4], (.30, .20), 1.20, 11),
    ([0, 0, 3], (.30, .20), .95, 10),
    ([0, 2, 0], (.30, .40), np.nextafter(.80, 1.), 10),
])
def test_greedy_lateral_boundary_and_sampling(center, spacing, limit, expected):
    final, changes = greedy_tracking([[10], [50]], [[[0, 0, 0]], [center]], spacing, limit, 0.)
    assert final == [[10], [expected]]
    assert changes == [[[10, 10]], [[50, expected]]]


@pytest.mark.parametrize("planes,scale,limit,expected", [
    (2, 1.5, 2., 11),
    (2, 1.5, np.nextafter(3., 0.), 11),
    (2, 1.5, 3., 10),
    (2, 1.5, np.nextafter(3., 4.), 10),
    (2, .75, 2., 10),
    (2, 1., 2., 10),
    (1, 1.5, 0., 11),
    (0, 1.5, 0., 10),
    (1, 1., 0., 11),
    (3, .7, 3 * .7, 10),
])
def test_greedy_axial_boundary_and_zero(planes, scale, limit, expected):
    final, changes = greedy_tracking([[10], [50]], [[[0, 0, 0]], [[planes, 0, 0]]],
                                     (1., 1.), 7.5, limit, z_scale=scale)
    assert final == [[10], [expected]]
    assert changes == [[[10, 10]], [[50, expected]]]


@pytest.mark.parametrize("spacing,selected", [((.30, .20), 50), ((1., 1.), 51)])
def test_greedy_selects_mutual_nearest_in_the_selected_units(spacing, selected):
    centers = [[[0, 0, 0]], [[0, 4, 0], [0, 0, 3]]]
    _, changes = greedy_tracking([[10], [50, 51]], centers, spacing, 7.5, 2.)
    assert dict(changes[1])[selected] == 10
    assert dict(changes[1])[101 - selected] == 11
    assert centers == [[[0, 0, 0]], [[0, 4, 0], [0, 0, 3]]]


def test_axial_exclusion_cannot_be_selected_above_old_penalty():
    final, changes = greedy_tracking([[10], [50]], [[[0, 0, 0]], [[2, 0, 0]]],
                                     (1., 1.), 101., 2., z_scale=1.5)
    assert final == [[10], [11]]
    assert changes == [[[10, 10]], [[50, 11]]]


def test_greedy_resolves_once_and_preserves_saved_geometry(tmp_path):
    labels = np.zeros((3, 3, 18, 19), dtype=np.uint16)
    labels[0, 0, 4:6, 4:6] = 11
    labels[1, 0, 4:6, 8:10] = labels[2, 0, 4:6, 8:10] = 51
    labels[1, 0, 7:9, 4:6] = labels[2, 0, 7:9, 4:6] = 52
    images = (labels > 0).astype(np.uint16) * 100
    source = tmp_path / "movie.ome.tif"
    tifffile.imwrite(source, images, ome=True, photometric="minisblack", metadata={"axes": "TZYX"})
    original = source.read_bytes()
    results = tmp_path / "results"
    results.mkdir()
    for t, frame in enumerate(labels):
        np.save(results / f"{t}.npy", frame)
    tracker = cellSegTrack(source, str(results),
                           calibration={"voxel_size_um": (1.5, .30, .20)},
                           tracking_args={"distance_th": 1., "z_th": 2., "z_th_units": "planes"})
    with patch.object(celltrack, "tracking_distances", wraps=tracking_distances) as resolve:
        tracker.track()
        results = Path(tracker.path_to_save)
    assert resolve.call_count == 1
    expected = labels.copy()
    expected[labels == 51] = 11
    expected[labels == 52] = 12
    np.testing.assert_array_equal(np.stack([np.load(results / f"{t}.npy") for t in range(3)]), expected)
    assert source.read_bytes() == original
