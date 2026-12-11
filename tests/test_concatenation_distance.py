from unittest.mock import Mock

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.segmentation.segmentation import (
    check_and_fill_concatenation3D_args,
    resolve_concatenation_distance,
)
from qlivecell.celltrack.core.segmentation.segmentation_tools import (
    concatenate_to_3D,
    separate_concatenated_cells,
)


@pytest.mark.parametrize("slices", [1, 2])
def test_default_threshold(slices):
    args = check_and_fill_concatenation3D_args({})
    assert args["distance_th"] == 3.
    assert args["distance_th_units"] == "um"
    scale = (1., 1.) if slices == 1 else (.3, .2)
    assert resolve_concatenation_distance(args, (None, .3, .2), slices) == (3., scale)


@pytest.mark.parametrize("units", ["UM", "µm", "pixels", "planes", None, 1])
def test_invalid_concatenation_units(units):
    args = check_and_fill_concatenation3D_args({"distance_th_units": units})
    with pytest.raises(ValueError, match='distance_th_units must be "um" or "px"'):
        resolve_concatenation_distance(args, (None, .3, .2), 3)


def test_explicit_pixel_threshold():
    args = check_and_fill_concatenation3D_args({"distance_th": 4., "distance_th_units": "px"})
    assert resolve_concatenation_distance(args, (None, None, None), 3) == (4., (1., 1.))


@pytest.mark.parametrize("voxel_size", [(None, .3, None), (None, None, .2)])
def test_physical_threshold_requires_both_lateral_sizes(voxel_size):
    args = check_and_fill_concatenation3D_args({"distance_th": 12.})
    with pytest.raises(ValueError, match=r'calibration\["voxel_size_um"\].*distance_th_units="px"'):
        resolve_concatenation_distance(args, voxel_size, 3)


@pytest.mark.parametrize("units", ["um", "px"])
@pytest.mark.parametrize("value", [0., -1., np.nan, np.inf, True, "3", None])
def test_invalid_selected_threshold(units, value):
    args = check_and_fill_concatenation3D_args({"distance_th": value, "distance_th_units": units})
    with pytest.raises(ValueError, match="distance_th must be finite and positive"):
        resolve_concatenation_distance(args, (None, .3, .2), 3)


@pytest.mark.parametrize("name", ["distance_th_z", "distance_th_um", "distance_th_px"])
def test_old_threshold_name_is_rejected(name):
    with pytest.raises(ValueError, match=f"Unknown 3D concatenation argument '{name}'"):
        check_and_fill_concatenation3D_args({name: 3.})


def concatenate(points, voxel_size, **kwargs):
    stack = np.ones((len(points), 48, 48), dtype=np.uint16)
    masks = [[np.array([[x, y]], dtype=np.uint16) for x, y in plane] for plane in points]
    outlines = [plane.copy() for plane in masks]
    args = check_and_fill_concatenation3D_args(kwargs)
    distance = resolve_concatenation_distance(args, voxel_size, len(points))
    return concatenate_to_3D(stack, outlines, masks, args, *distance)


@pytest.mark.parametrize("z_size", [None, .75, 8.])
def test_physical_distance_is_independent_of_sampling(z_size):
    coarse = [[(10, 10)], [(12, 10)]]
    fine = [[(20, 20)], [(24, 20)]]
    assert concatenate(coarse, (z_size, 1., 1.)) == [[0], [0]]
    assert concatenate(fine, (z_size, .5, .5)) == [[0], [0]]
    assert concatenate(fine, (z_size, .5, .5), distance_th=2.) == [[0], [1]]


def test_unequal_lateral_pixel_sizes():
    voxel_size = (8., .30, .20)
    along_x = [[(10, 10)], [(14, 10)]]
    along_y = [[(10, 10)], [(10, 14)]]
    assert concatenate(along_x, voxel_size, distance_th=1.) == [[0], [0]]
    assert concatenate(along_y, voxel_size, distance_th=1.) == [[0], [1]]


def test_threshold_is_strict():
    points = [[(28, 12)], [(43, 12)]]
    assert concatenate(points, (8., .3, .2)) == [[0], [1]]  # 15 * .2 == 3 µm.
    assert concatenate(points, (8., .3, .2), distance_th=3.01) == [[0], [0]]
    assert concatenate(points, (None, None, None),
                       distance_th=15., distance_th_units="px") == [[0], [1]]


@pytest.mark.parametrize("points,pixels,physical", [
    ([[(12, 16), (16, 13)], [(16, 16)]], [[0, 1], [1]], [[0, 1], [0]]),
    ([[(16, 16)], [(16, 13), (12, 16)]], [[0], [0, 1]], [[0], [1, 0]]),
])
def test_candidate_ranking_uses_selected_units(points, pixels, physical):
    # Four X pixels are .8 µm, and three Y pixels are .9 µm.
    voxel_size = (8., .30, .20)
    assert concatenate(points, voxel_size, distance_th=5., distance_th_units="px") == pixels
    assert concatenate(points, voxel_size) == physical


def test_physical_concatenation_resolves_calibration_before_inference(tmp_path):
    stack = np.zeros((2, 20, 20), dtype=np.uint16)
    stack[0, 10, 10] = stack[1, 10, 14] = 100
    source = tmp_path / "stack.ome.tif"
    tifffile.imwrite(source, stack, ome=True, photometric="minisblack", metadata={"axes": "ZYX"})
    labels = (stack > 0).astype(np.uint16)
    model = Mock()
    model.eval.side_effect = [(plane, {}) for plane in labels]
    segmentation = {"method": "cellpose2D", "model": model}

    results = tmp_path / "uncalibrated"
    tracker = cellSegTrack(source, str(results), segmentation_args=segmentation.copy())
    with pytest.raises(ValueError, match="requires X and Y pixel sizes"):
        tracker.cell_segmentation()
    model.eval.assert_not_called()
    assert list(results.glob("*.npy")) == []

    results = tmp_path / "calibrated"
    tracker = cellSegTrack(source, str(results), segmentation_args=segmentation,
                           calibration={"voxel_size_um": (None, .30, .20)})
    tracker.cell_segmentation()
    # Four native pixels along X correspond to .8 µm, within the default 3 µm.
    np.testing.assert_array_equal(np.load(results / "0.npy"), labels)


def test_reassigned_label_is_reserved_for_later_sections():
    points = [[(10, 10)], [(7, 10), (9, 10), (22, 10)]]
    assert concatenate(points, (None, None, None), distance_th=4.,
                       distance_th_units="px") == [[0], [1, 0, 2]]


def test_reassigned_label_is_reserved_across_an_empty_plane():
    points = [[(10, 10)], [(7, 10), (9, 10)], [], [(22, 10)]]
    assert concatenate(points, (None, None, None), distance_th=4.,
                       distance_th_units="px") == [[0], [1, 0], [], [2]]


def test_valley_without_two_strict_peaks_keeps_native_sections():
    intensities = np.array([4, 4, 1, 4, 4], dtype=np.uint16)
    stack = np.broadcast_to(intensities[:, None, None], (5, 6, 8))
    masks = [[np.array([[2, 2]], dtype=np.uint16)] for z in range(len(stack))]
    outlines = [plane.copy() for plane in masks]
    labels = concatenate_to_3D(
        stack, outlines, masks, check_and_fill_concatenation3D_args({}), 4., (1., 1.)
    )
    assert labels == [[0]] * 5
    for plane in masks:
        np.testing.assert_array_equal(plane, [[[2, 2]]])


@pytest.mark.parametrize("intensities,near,barriers", [
    ([4, 1, 4, 4], 4, []),
    ([4, 4, 1, 4], 4, []),
    ([4, 1, 4], 4, [1]),
    ([4, 3, 4], 4, []),
    ([10, 7, 10], 4, [1]),
    ([4, 1, 5, 0, 2, 2], 1, [1]),
])
def test_valley_separation_preserves_retained_sections(intensities, near, barriers):
    profile = np.array(intensities, dtype=np.uint16)
    stack = np.broadcast_to(profile[:, None, None], (len(profile), 6, 8))
    mask = np.array([[2, 2]], dtype=np.uint16)
    labels = [[0] for z in range(len(profile))]
    masks = [[mask.copy()] for z in range(len(profile))]
    outlines = [[mask.copy()] for z in range(len(profile))]
    args = check_and_fill_concatenation3D_args({
        "near_th_cellbarriers": near,
        "overlap_gradient_th": .3,
    })

    separate_concatenated_cells(stack, labels, outlines, masks, args)

    assert [z for z, plane in enumerate(labels) if not plane] == barriers
    for z, plane in enumerate(labels):
        if z in barriers:
            assert masks[z] == outlines[z] == []
        else:
            assert plane == [0]
            np.testing.assert_array_equal(masks[z], [mask])
            np.testing.assert_array_equal(outlines[z], [mask])


def test_minimum_planes_retains_final_associations():
    points = [[15, 19], [16, 17, 22], [18, 22], [13], [10]]
    stack = np.ones((5, 6, 30), dtype=np.uint16)
    masks = [[np.array([[x, 2]], dtype=np.uint16) for x in plane] for plane in points]
    outlines = [plane.copy() for plane in masks]
    args = check_and_fill_concatenation3D_args({"min_cell_planes": 3, "z_neighborhood": 0})

    labels = concatenate_to_3D(stack, outlines, masks, args, 7., (1., 1.))

    assert labels == [[1], [2, 1], [2, 1], [2], [2]]
    for z, xs in enumerate([[19], [17, 22], [18, 22], [13], [10]]):
        expected = np.array([[[x, 2]] for x in xs], dtype=np.uint16)
        np.testing.assert_array_equal(masks[z], expected)
        np.testing.assert_array_equal(outlines[z], expected)


@pytest.mark.parametrize("minimum,expected", [
    (0, [[], [0], [], [1], [1], [1]]),
    (1, [[], [0], [], [1], [1], [1]]),
    (2, [[], [], [], [1], [1], [1]]),
    (3, [[], [], [], [1], [1], [1]]),
    (4, [[], [], [], [], [], []]),
])
def test_minimum_planes_with_empty_planes(minimum, expected):
    points = [[], [(10, 10)], [], [(10, 10)], [(10, 10)], [(10, 10)]]
    assert concatenate(points, (None, None, None), distance_th=4.,
                       distance_th_units="px", min_cell_planes=minimum) == expected


@pytest.mark.parametrize("minimum,expected", [
    (2, [[0], [0], [], [1], [1]]),
    (3, [[], [], [], [], []]),
])
def test_minimum_planes_after_barrier_removal(minimum, expected):
    intensities = np.array([100, 80, 10, 80, 100], dtype=np.uint16)
    stack = np.broadcast_to(intensities[:, None, None], (5, 6, 8))
    mask = np.array([[2, 3]], dtype=np.uint16)
    masks = [[mask.copy()] for z in range(len(stack))]
    outlines = [[mask.copy()] for z in range(len(stack))]
    args = check_and_fill_concatenation3D_args({"min_cell_planes": minimum})

    labels = concatenate_to_3D(stack, outlines, masks, args, 4., (1., 1.))

    assert labels == expected
    for z, plane in enumerate(labels):
        if plane:
            np.testing.assert_array_equal(masks[z], [mask])
            np.testing.assert_array_equal(outlines[z], [mask])
        else:
            assert masks[z] == outlines[z] == []
