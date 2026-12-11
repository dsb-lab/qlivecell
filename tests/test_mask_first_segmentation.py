from types import SimpleNamespace
from unittest.mock import Mock, patch

import matplotlib.pyplot as plt
import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.dataclasses import MAX_CELL_LABEL
from qlivecell.celltrack.core.plot.PA import get_cell_PACP
from qlivecell.celltrack.core.segmentation.segmentation import (
    cell_segmentation3D,
    check_and_fill_concatenation3D_args,
    fill_segmentation_args,
)
from qlivecell.celltrack.core.segmentation.segmentation_tools import concatenate_to_3D
from qlivecell.celltrack.core.tools.cell_tools import (
    extract_jitcells_from_label_stack,
    outline_from_mask_nb,
    update_jitcells,
)
from qlivecell.celltrack.core.tools.input_tools import tif_reader_5D
from qlivecell.celltrack.core.tools.save_tools import read_split_times, save_4Dstack_labels
from test_cell_discontinuities import check_caches, observations


METHODS = ("cellpose2D", "cellpose3D", "stardist2D", "stardist3D")


def fixed_model(raster, method):
    model = Mock()
    outputs = [raster] if method.endswith("3D") else raster
    inference = model.predict_instances if method.startswith("stardist") else model.eval
    inference.side_effect = [(output, {}) for output in outputs]
    return model, inference


def segment(raster, method, images=None):
    model, inference = fixed_model(raster, method)
    if images is None:
        images = np.full((len(raster), 1, *raster.shape[-2:]), 1000, dtype=np.uint16)
    args, method_args = fill_segmentation_args({"method": method, "model": model})
    result = cell_segmentation3D(images, args, method_args)
    assert inference.call_count == (1 if method.endswith("3D") else len(images))
    return result


@pytest.fixture
def geometries():
    plane = np.zeros((29, 68), dtype=np.uint16)
    plane[2:8, 2:9] = 3
    plane[2:9, 12:19] = 7
    plane[5:9, 15:19] = 0  # concave
    plane[2:10, 23:31] = 10
    plane[4:8, 25:29] = 0  # hole
    plane[2:13, 35:46] = 16
    plane[4:11, 37:44] = 0
    plane[6:9, 39:42] = 18  # cell inside a ring
    plane[2:7, 51:56] = 25
    plane[4, 56:61] = 25  # protrusion
    plane[17:21, 2:6] = 31
    plane[21:25, 9:13] = 31  # detached component
    plane[17, 19] = 36
    plane[17, 23:29] = 42  # collinear
    plane[17, 32:34] = 49
    plane[17:22, 38:43] = 52
    plane[17:22, 43:48] = 59  # adjacent
    return plane


def assert_exact_planes(raster, outlines, masks, labels):
    assert len(outlines) == len(masks) == len(raster)
    for z, plane in enumerate(raster):
        source_labels = [int(label) for label in np.unique(plane) if label != 0]
        assert len(outlines[z]) == len(masks[z]) == len(source_labels)
        if labels is not None:
            assert labels[z] == [label - 1 for label in source_labels]
        # Exact per-label coordinates imply IoU 1 and exclusive ownership.
        for label, outline, mask in zip(source_labels, outlines[z], masks[z]):
            np.testing.assert_array_equal(mask, np.argwhere(plane == label)[:, ::-1])
            assert mask.dtype == outline.dtype == np.uint16
            assert mask.flags.c_contiguous and outline.flags.c_contiguous
            assert len(outline)
            assert np.all(plane[outline[:, 1], outline[:, 0]] == label)
            np.testing.assert_array_equal(outline, outline_from_mask_nb(mask))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("fixture", ["mixed", "empty", "no-background"])
def test_model_mask_geometry_is_exact(method, fixture, geometries):
    plane = {
        "mixed": geometries,
        "empty": np.zeros_like(geometries),
        "no-background": np.full_like(geometries, 17),
    }[fixture]
    raster = np.stack((plane, np.roll(plane, 1, axis=1)))
    outlines, masks, labels = segment(raster, method)
    assert (labels is None) == method.endswith("2D")
    assert_exact_planes(raster, outlines, masks, labels)


@pytest.mark.parametrize("method", ["cellpose2D", "stardist2D"])
def test_2d_model_labels_can_exceed_persistent_capacity(method):
    raster = np.array([[[100_000, 0, 100, 100_000]]], dtype=np.int32)
    outlines, masks, labels = segment(raster, method)
    assert labels is None
    assert_exact_planes(raster, outlines, masks, labels)


def test_native_3d_label_capacity():
    raster = np.array([[[1, MAX_CELL_LABEL + 1]], [[MAX_CELL_LABEL + 1, 0]]], dtype=np.int32)
    assert_exact_planes(raster, *segment(raster, "cellpose3D"))
    raster[1, 0, 0] += 1
    with pytest.raises(OverflowError, match="Maximum cell label capacity"):
        segment(raster, "cellpose3D")


@pytest.mark.parametrize("method", ["cellpose2D", "cellpose3D"])
@pytest.mark.parametrize("invalid", [-1, 1.5, np.nan])
def test_invalid_model_labels_are_rejected(method, invalid):
    raster = np.array([[[0, invalid, 1]]])
    with pytest.raises(ValueError, match="Raster labels must be non-negative integers"):
        segment(raster, method)


def test_coordinate_capacity_is_checked_before_narrowing():
    raster = np.zeros((1, 1, 65536), dtype=np.uint16)
    raster[0, 0, -1] = 1
    assert_exact_planes(raster, *segment(raster, "cellpose3D"))
    oversized = np.pad(raster, ((0, 0), (0, 0), (1, 0)))
    with pytest.raises(ValueError, match="coordinate capacity"):
        segment(oversized, "cellpose3D")


@pytest.mark.parametrize("method", ["cellpose2D", "cellpose3D"])
def test_model_output_must_match_image_grid(method):
    raster = np.zeros((1, 4, 5), dtype=np.uint16)
    images = np.ones((1, 1, 5, 4), dtype=np.uint16)
    with pytest.raises(ValueError, match="matching .* label raster"):
        segment(raster, method, images)


def test_2d_intensity_and_minimum_plane_filters_use_exact_masks():
    raster = np.zeros((3, 10, 12), dtype=np.uint16)
    raster[:, 2, 2] = 1
    raster[1, 5, 8] = 2  # Too far to link and too short to retain.
    raster[1, 7, 2] = 3  # Too dim to retain.
    signal = np.full_like(raster, 1000)
    signal[1, 7, 2] = 1
    outlines, masks, _ = segment(raster, "cellpose2D", signal[:, None])
    retained = raster.copy()
    retained[retained == 3] = 0
    assert_exact_planes(retained, outlines, masks, None)

    args = check_and_fill_concatenation3D_args({"min_cell_planes": 2})
    labels = concatenate_to_3D(signal, outlines, masks, args, 3., (1., 1.))
    retained[retained == 2] = 0
    assert_exact_planes(retained, outlines, masks, labels)


def test_2d_barrier_removes_plane_without_rebuilding_surviving_masks():
    raster = np.zeros((3, 10, 12), dtype=np.uint16)
    raster[:, 2:7, 2:8] = 1
    raster[:, 3:6, 3:7] = 0
    signal = np.full_like(raster, 1000)
    signal[1] = 1
    outlines, masks, _ = segment(raster, "cellpose2D", signal[:, None])
    labels = concatenate_to_3D(
        signal, outlines, masks, check_and_fill_concatenation3D_args({}), 3., (1., 1.)
    )
    assert labels == [[0], [], [1]]
    raster[1] = 0
    assert_exact_planes(raster, outlines, masks, None)


def make_tracker(tmp_path, images, method, model, **kwargs):
    movie = tmp_path / "movie.tif"
    tifffile.imwrite(
        movie, images, imagej=True, metadata={"axes": "TZYX", "spacing": 2}
    )
    return cellSegTrack(
        str(movie), str(tmp_path / "results"),
        segmentation_args={"method": method, "model": model},
        **kwargs,
    )


@pytest.mark.parametrize("center_method", ["centroid", "weighted_centroid"])
@pytest.mark.parametrize("case", ["empty", "single", "mixed"])
def test_segmentation_initializes_cell_caches_before_save(tmp_path, case, center_method):
    raster = np.zeros((3, 7, 9), dtype=np.uint16)
    images = np.zeros((1, *raster.shape), dtype=np.uint16)
    if case != "empty":
        raster[1, 2, 2:4] = 1
        images[0, 1, 2, 2:4] = [3, 9]
    if case == "mixed":
        # Equal weighted sums at z1 and z2, and equal areas at z0 and z2.
        raster[0, 1, 1:4] = raster[2, 3, 3:6] = 1
        images[0, 2, 3, 3:6] = [2, 3, 7]
        # A separate, dark cell with a tie in both methods.
        raster[0, 4, 6:8] = raster[1, 5, 5:7] = 4

    model, _ = fixed_model(raster, "cellpose3D")
    tracker = make_tracker(tmp_path, images, "cellpose3D", model)
    tracker._seg_args["compute_center_method"] = center_method
    labels = [int(value) - 1 for value in np.unique(raster) if value]

    def check_before_save(cells, *args, **kwargs):
        assert [cell.label for cell in cells] == labels
        assert tracker.max_label == max(labels, default=-1)
        for cell in cells:
            assert list(cell.times) == [0]
            assert not cell._rem
            pixels = raster == cell.label + 1
            assert list(cell.zs[0]) == list(np.flatnonzero(pixels.any(axis=(1, 2))))
            for z, mask, outline in zip(cell.zs[0], cell.masks[0], cell.outlines[0]):
                np.testing.assert_array_equal(mask, np.argwhere(pixels[z])[:, ::-1])
                np.testing.assert_array_equal(outline, outline_from_mask_nb(mask))
        check_caches(cells, images, center_method)
        if cells:
            update.assert_called_once()
            assert update.call_args.args[0] is cells

    target = "qlivecell.celltrack.celltrack."
    with (
        patch(target + "update_jitcells", wraps=update_jitcells) as update,
        patch(target + "save_cells_to_labels_stack", side_effect=check_before_save) as save,
    ):
        tracker.cell_segmentation()
    save.assert_called_once()


@pytest.mark.parametrize("count", [MAX_CELL_LABEL + 1, MAX_CELL_LABEL + 2])
def test_allocated_2d_labels_are_checked_before_correspondence(tmp_path, count):
    # Exercise the actual allocator at the ingestion boundary without quadratic
    # center/label lookups or building tens of thousands of cells for this test.
    images = np.ones((1, 1, 4, 6), dtype=np.uint16)
    model = SimpleNamespace(eval=lambda image: None)
    tracker = make_tracker(
        tmp_path, images, "cellpose2D", model,
        concatenation3D_args={"do_3Dconcatenation": False},
    )
    points = np.array([[1, 1]], dtype=np.uint16)
    planes = [[points] * count]
    target = "qlivecell.celltrack.celltrack."
    with (
        patch(target + "cell_segmentation3D", return_value=(planes, planes, None)),
        patch(target + "get_labels_centers") as centers,
    ):
        if count > MAX_CELL_LABEL + 1:
            with pytest.raises(OverflowError, match="Maximum cell label capacity"):
                tracker.cell_segmentation()
            centers.assert_not_called()
            assert not list((tmp_path / "results").glob("*.npy"))
        else:
            centers.return_value = ([[]], [], [], [])
            tracker.cell_segmentation()
            assert centers.call_args.args[1] == [[list(range(MAX_CELL_LABEL + 1))]]


def test_native_3d_returns_to_original_z_grid(tmp_path):
    images = np.full((1, 3, 7, 8), 500, dtype=np.uint16)
    raster = np.zeros((4, 7, 8), dtype=np.uint16)
    raster[np.arange(4), np.arange(4), 2] = 3
    model, inference = fixed_model(raster, "cellpose3D")
    tracker = make_tracker(tmp_path, images, "cellpose3D", model,
                           calibration={"voxel_size_um": (1.5, .25, .25)})
    tracker._seg_args["make_isotropic"] = [True, 1.0]
    projected = np.repeat(images[0, :1, None], 4, axis=0)
    with patch("qlivecell.celltrack.celltrack.isotropize_stackRGB",
               return_value=(projected, [0, 2, 3])) as isotropize:
        tracker.cell_segmentation()
    assert isotropize.call_args.args[1] == [1.5, .25, .25]
    assert inference.call_args.args[0] is projected
    saved = read_split_times(tracker.path_to_save, [0], extension=".npy")
    np.testing.assert_array_equal(saved[0], raster[[0, 2, 3]])


@pytest.mark.parametrize("method,tracking", [("cellpose2D", "greedy"), ("stardist3D", "hungarian")])
def test_mask_first_tracking_and_raster_roundtrip(tmp_path, method, tracking):
    plane = np.zeros((20, 32), dtype=np.uint16)
    plane[3:9, 3:9] = 4
    plane[4:8, 4:8] = 0
    plane[11:14, 18:21] = plane[11:14, 24:27] = 7
    model_raster = np.array([np.stack([np.roll(plane, t, axis=-1)] * 2) for t in range(3)])
    model_raster[1] = np.where(model_raster[1] != 0, 11 - model_raster[1], 0)
    images = np.full_like(model_raster, 500)
    images[:, :, 0, 0] = 100

    model = Mock()
    if method == "cellpose2D":
        model.eval.side_effect = [(plane, {}) for frame in model_raster for plane in frame]
    else:
        model.predict_instances.side_effect = [(frame, {}) for frame in model_raster]
    concat_args = {}
    tracking_args = {"method": tracking}
    if method == "cellpose2D":
        concat_args = {"distance_th": 3., "distance_th_units": "px"}
        tracking_args.update(distance_th=7.5, distance_th_units="px",
                             z_th=2, z_th_units="planes")
    else:
        tracking_args.update(distance_units="px", z_th_units="planes")
    tracker = make_tracker(tmp_path, images, method, model,
                           tracking_args=tracking_args, concatenation3D_args=concat_args)
    tracker.cell_segmentation()
    segmented = read_split_times(tracker.path_to_save, range(3), extension=".npy")
    mapping = np.array([0, 1, 2] if method == "cellpose2D" else [0, 4, 7], dtype=np.uint16)
    expected = mapping[np.where(model_raster == 4, 1, np.where(model_raster == 7, 2, 0))]
    np.testing.assert_array_equal(segmented, expected)

    tracker.cell_tracking()
    tracked = read_split_times(tracker.path_to_save, range(3), extension=".npy")
    np.testing.assert_array_equal(tracked != 0, model_raster != 0)
    for t in range(3):
        np.testing.assert_array_equal(tracked[t], np.roll(tracked[0], t, axis=-1))

    tracker.load(load_ct_info=False)
    check_caches(tracker.jitcells, images, "weighted_centroid")
    expected_masks = observations(tracker.jitcells)
    save_4Dstack_labels(str(tmp_path) + "/", "labels", tracker.jitcells, tracker.CT_info)
    exported, _ = tif_reader_5D(str(tmp_path / "labels.ome.tif"))
    restored = read_split_times(tracker.path_to_save, range(3), extension=".npy")
    np.testing.assert_array_equal(exported[:, :, 0], restored)
    np.testing.assert_array_equal(restored != 0, model_raster != 0)
    reloaded = extract_jitcells_from_label_stack(exported[:, :, 0])
    update_jitcells(reloaded, images, "weighted_centroid")
    assert observations(reloaded) == expected_masks

    tracker.plot(block_plot=False)
    actions = tracker.PACP
    try:
        actions.z = 0
        np.testing.assert_array_equal(tracker._masks_stack[0, 0, :, :, 3] > 0, plane > 0)
        first = get_cell_PACP(actions, SimpleNamespace(xdata=19, ydata=12))
        assert first[0] is not None
        assert get_cell_PACP(actions, SimpleNamespace(xdata=25, ydata=12)) == first
        for x, y in ((22, 12), (5, 5)):
            assert get_cell_PACP(actions, SimpleNamespace(xdata=x, ydata=y)) == (None, None)
    finally:
        plt.close(actions.fig)


def test_concatenated_nonconsecutive_labels_track_and_reopen(tmp_path):
    raster = np.zeros((3, 3, 20, 32), dtype=np.uint16)
    raster[:, :, 3:8, 3:7] = 1
    raster[:, 0, 9:11, 12:14] = 2
    raster[:, :, 13:18, 22:26] = 3
    images = np.full_like(raster, 500)
    model = Mock()
    model.eval.side_effect = [(plane, {}) for frame in raster for plane in frame]
    tracker = make_tracker(
        tmp_path, images, "cellpose2D", model,
        tracking_args={"method": "hungarian", "distance_units": "px", "z_th_units": "planes"},
        concatenation3D_args={"distance_th": 3., "distance_th_units": "px", "min_cell_planes": 3},
    )
    expected = raster.copy()
    expected[expected == 2] = 0

    tracker.cell_segmentation()
    np.testing.assert_array_equal(read_split_times(tracker.path_to_save, range(3), extension=".npy"), expected)

    tracker.cell_tracking()
    np.testing.assert_array_equal(read_split_times(tracker.path_to_save, range(3), extension=".npy"), expected)

    tracker.load()
    # Loading uses the existing display-label compaction. Segmentation and
    # tracking above keep their original, nonconsecutive raster labels.
    expected[expected == 3] = 2
    assert [cell.label for cell in tracker.jitcells] == [0, 1]
    np.testing.assert_array_equal(read_split_times(tracker.path_to_save, range(3), extension=".npy"), expected)
    for cell in tracker.jitcells:
        assert list(cell.times) == [0, 1, 2]
        for tid, t in enumerate(cell.times):
            for zid, z in enumerate(cell.zs[tid]):
                mask = np.argwhere(expected[t, z] == cell.label + 1)[:, ::-1]
                np.testing.assert_array_equal(cell.masks[tid][zid], mask)

    tracker.plot(block_plot=False)
    try:
        np.testing.assert_array_equal(tracker._masks_stack[0, 0, :, :, 3] > 0, expected[0, 0] > 0)
    finally:
        plt.close(tracker.PACP.fig)
