import json
from threading import Lock
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.segmentation.channel_transforms import channel_combination
from qlivecell.celltrack.core.segmentation.preprocessing import check_preprocessing_args
from qlivecell.celltrack.core.segmentation.segmentation import (
    cell_segmentation3D, check_segmentation_args, fill_segmentation_args,
)
from test_cell_discontinuities import check_caches


class Predictor:
    def __init__(self, segment):
        self.segment = segment
        self.lock = Lock()

    @property
    def instanseg(self):
        raise AssertionError("Checkpoint metadata must not be inspected.")

    def eval_small_image(self, image, **kwargs):
        result = self.segment(image, **kwargs)
        return SimpleNamespace(detach=lambda: SimpleNamespace(
            cpu=lambda: SimpleNamespace(numpy=lambda: result)))


@pytest.mark.parametrize("options, error, message", [
    ({"target": "cells"}, Exception, "no model provided"),
    ({"model": None, "target": "cells"}, TypeError, "preloaded InstanSeg predictor"),
    ({"model": Predictor(None)}, ValueError, "requires target"),
    ({"model": Predictor(None), "target": "whole_cell"}, ValueError, "requires target"),
    ({"model": Predictor(None), "target": "all_outputs"}, ValueError, "requires target"),
    ({"model": Predictor(None), "target": "cells", "normalise": 0}, TypeError, "normalise must be"),
    ({"model": Predictor(None), "target": "cells", "pixel_size": .5}, Exception, "key pixel_size"),
    ({"model": Predictor(None), "target": "cells", "rescale_output": False}, Exception, "key rescale_output"),
])
def test_invalid_instanseg_configuration(options, error, message):
    args = dict(method="instanseg2D", **options)
    with pytest.raises(error, match=message):
        check_segmentation_args(args)
        fill_segmentation_args(args)


@pytest.mark.parametrize("target, normalise", [("nuclei", True), ("cells", False)])
def test_instanseg_forwards_arguments_without_inspecting_checkpoint(target, normalise):
    optional = {} if normalise else dict(
        mask_threshold=.6, seed_threshold=.45, fg_threshold=.4, peak_distance=5,
        overlap_threshold=.3, window_size=48, cleanup_fragments=False,
    )
    shape = (5, 6)

    def segment(plane, **kwargs):
        assert plane.shape == (1, *shape)
        assert kwargs == dict(pixel_size=.5, target=target, normalise=normalise,
                              return_image_tensor=False, rescale_output=True, **optional)
        return np.zeros((1, 1, *shape), dtype=np.float32)

    options = dict(method="instanseg2D", model=Predictor(segment), target=target, **optional)
    if normalise:
        options["seed_threshold"] = None
    else:
        options["normalise"] = False
    original = options.copy()
    check_segmentation_args(options)
    args, method_args = fill_segmentation_args(options)
    original_method_args = method_args.copy()
    _, masks, _ = cell_segmentation3D(np.ones((1, 1, *shape)), args, method_args,
                                       voxel_size=(None, .5, .5))
    assert masks == [[]]
    assert options == original and method_args == original_method_args


@pytest.mark.parametrize("yx, spatial, working_shape, pixel_size", [
    ((.5, .5), None, (5, 6), .5),
    ((.5, .504), None, (5, 6), .502),
    ((.504, .5), None, (5, 6), .502),
    ((.4, .6), {"scale": (1, 1.5)}, (5, 9), .4),
    ((.41, .54), {"scale": (1.45, 1.8)}, (7, 11), (.41 * 5 / 7 + .54 * 6 / 11) / 2),
    ((.501, .499), {"target_spacing_um": .26}, (10, 12), .25),
])
def test_instanseg_resolves_achieved_lateral_spacing(yx, spatial, working_shape, pixel_size):
    stack = np.ones((1, 1, 5, 6), dtype=np.uint16)
    voxel_size = (None, *yx)
    operations = [] if spatial is None else check_preprocessing_args([
        dict(method="spatial_resampling", scope="plane", **spatial),
    ], voxel_size=voxel_size, spatial_shape=(1, 5, 6), segment3D=False)

    def segment(plane, **kwargs):
        assert plane.shape == (1, *working_shape)
        assert kwargs["pixel_size"] == pytest.approx(pixel_size, rel=1e-14)
        return np.zeros((1, 1, *working_shape), dtype=np.float32)

    args, method_args = fill_segmentation_args({
        "method": "instanseg2D", "model": Predictor(segment), "target": "nuclei",
    })
    _, masks, _ = cell_segmentation3D(stack, args, method_args, voxel_size=voxel_size,
                                       preprocessing_args=operations)
    assert masks == [[]]


@pytest.mark.parametrize("yx, resample, message", [
    ((None, .5), False, "known positive"),
    ((.5, None), True, "known positive"),
    ((0, .5), False, "known positive"),
    ((.5, np.inf), False, "known positive"),
    ((np.nan, .5), False, "known positive"),
    ((.49, .505), False, "approximately square"),
    ((.5, .55), True, "approximately square"),
])
def test_instanseg_rejects_unsuitable_calibration_before_prediction(yx, resample, message):
    voxel_size = (None, *yx)
    operations = check_preprocessing_args([
        {"method": "spatial_resampling", "scope": "plane", "scale": 2},
    ], voxel_size=voxel_size, spatial_shape=(1, 5, 6), segment3D=False) if resample else ()
    args, method_args = fill_segmentation_args({
        "method": "instanseg2D", "model": Predictor(None), "target": "nuclei",
    })
    with pytest.raises(ValueError, match=message):
        cell_segmentation3D(np.ones((1, 1, 5, 6)), args, method_args,
                            voxel_size=voxel_size, preprocessing_args=operations)


@pytest.mark.parametrize("shape", [(1, 1, 1, 6), (1, 4, 3, 5)])
def test_instanseg_rejects_ambiguous_upstream_axes(shape):
    args, method_args = fill_segmentation_args({
        "method": "instanseg2D", "model": Predictor(None), "target": "cells",
    })
    with pytest.raises(ValueError, match="CYX channel inference"):
        cell_segmentation3D(np.ones(shape), args, method_args, voxel_size=(None, .5, .5))


@pytest.mark.parametrize("raster", [
    np.zeros((5, 6)), np.zeros((2, 1, 5, 6)), np.zeros((1, 2, 5, 6)),
    np.zeros((1, 1, 6, 5)), np.full((1, 1, 5, 6), 1.5),
    np.full((1, 1, 5, 6), -1), np.full((1, 1, 5, 6), np.nan),
    np.full((1, 1, 5, 6), np.inf), np.full((1, 1, 5, 6), 2**31, dtype=np.uint32),
    np.ones((1, 1, 5, 6), dtype=bool), np.ones((1, 1, 5, 6), dtype=complex),
])
def test_instanseg_rejects_invalid_rasters(raster):
    model = Predictor(lambda plane, **kwargs: raster)
    args, method_args = fill_segmentation_args({"method": "instanseg2D", "model": model, "target": "cells"})
    with pytest.raises(ValueError, match="must return"):
        cell_segmentation3D(np.ones((1, 1, 5, 6)), args, method_args, voxel_size=(None, .5, .5))


def test_instanseg_validates_working_labels_before_native_grid_restoration():
    raster = np.zeros((1, 1, 10, 12), dtype=np.float32)
    raster[0, 0, 0, 0] = -1
    model = Predictor(lambda plane, **kwargs: raster)
    args, method_args = fill_segmentation_args({"method": "instanseg2D", "model": model, "target": "cells"})
    operations = check_preprocessing_args([
        {"method": "spatial_resampling", "scope": "plane", "scale": 2},
    ], voxel_size=(None, .5, .5), spatial_shape=(1, 5, 6), segment3D=False)
    with pytest.raises(ValueError, match="nonnegative integer"):
        cell_segmentation3D(np.ones((1, 1, 5, 6)), args, method_args, voxel_size=(None, .5, .5),
                            preprocessing_args=operations)


@pytest.mark.parametrize("same_reference", [False, True])
def test_instanseg_protects_input_views(same_reference):
    stack = np.arange(60, dtype=np.uint16).reshape(2, 1, 5, 6)
    reference = stack if same_reference else stack + 100
    original = stack.copy()
    native = reference.copy()
    seen = []

    def segment(plane, **kwargs):
        np.testing.assert_array_equal(plane, original[len(seen)])
        assert not np.shares_memory(plane, stack)
        assert not np.shares_memory(plane, reference)
        seen.append(1)
        plane.fill(0)
        return np.zeros((1, 1, 5, 6), dtype=np.float32)

    args, method_args = fill_segmentation_args({
        "method": "instanseg2D", "model": Predictor(segment), "target": "cells",
    })
    _, masks, _ = cell_segmentation3D(stack, args, method_args, reference=reference, voxel_size=(None, .5, .5))
    assert masks == [[], []] and len(seen) == 2
    np.testing.assert_array_equal(stack, original)
    np.testing.assert_array_equal(reference, native)


def test_instanseg_reuses_combined_plane_after_ordered_selection():
    stack = np.broadcast_to(np.array([2, 5, 8], dtype=np.float32)[None, :, None, None],
                            (1, 3, 5, 6)).copy()
    original = stack.copy()
    operations = check_preprocessing_args([
        {"method": "channel_combination", "scope": "plane", "weights": [3, 2]},
    ], input_channels=[2, 0], channel_count=3)
    prepared = []

    def combine(plane, weights):
        prepared.append(channel_combination(plane, weights))
        return prepared[-1]

    def segment(plane, **kwargs):
        assert plane is prepared[0] and plane.shape == (1, 5, 6)
        np.testing.assert_array_equal(plane, 28)
        plane.fill(0)
        return np.zeros((1, 1, 5, 6), dtype=np.float32)

    args, method_args = fill_segmentation_args({
        "method": "instanseg2D", "model": Predictor(segment), "target": "nuclei",
    })
    with patch("qlivecell.celltrack.core.segmentation.preprocessing.channel_combination", side_effect=combine):
        cell_segmentation3D(stack, args, method_args, channel_selection=[2, 0],
                            preprocessing_args=operations, voxel_size=(None, .5, .5))
    np.testing.assert_array_equal(stack, original)


def test_instanseg_saves_native_masks_and_reopens_without_model(tmp_path):
    images = np.zeros((2, 2, 10, 12), dtype=np.uint16)
    images[:, 0] = 9
    images[:, 1, 0, 0] = 65_000
    source = tmp_path / "source.ome.tif"
    tifffile.imwrite(source, images, ome=True, photometric="minisblack", metadata={"axes": "ZCYX"})
    original = source.read_bytes()
    native = np.zeros((10, 12), dtype=np.int32)
    native[1:4, 1:5] = 7
    native[2, 2] = 0
    native[5, 2] = 7
    native[6:8, 8:10] = 80_000
    working = np.repeat(np.repeat(native, 2, axis=0), 2, axis=1).astype(np.float32)
    calls = []

    def segment(plane, **kwargs):
        assert plane.shape == (2, 20, 24)
        assert kwargs["pixel_size"] == .25
        np.testing.assert_array_equal(plane[1], 9)
        calls.append(1)
        plane.fill(0)
        return working[None, None]

    predictor = Predictor(segment)
    results = tmp_path / "results"
    tracker = cellSegTrack(
        source, str(results), analysis_channel=1, calibration={"voxel_size_um": (None, .5, .5)},
        segmentation_args={"method": "instanseg2D", "model": predictor, "input_channels": [1, 0],
                           "target": "cells"},
        preprocessing_args=[{"method": "spatial_resampling", "scope": "plane", "scale": 2}],
        concatenation3D_args={"distance_th_units": "px", "distance_th": 2},
    )
    tracker.run()
    assert len(calls) == 2 and tracker._seg_args["model"] is predictor
    np.testing.assert_array_equal(tracker.hyperstack[0], images)
    expected = np.where(native == 7, 1, np.where(native == 80_000, 2, 0))
    np.testing.assert_array_equal(np.load(results / "0.npy"), [expected, expected])
    saved = json.loads((results / "metadata.json").read_text())["args"]["seg_args"]
    assert saved["method"] == "instanseg2D" and saved["model"] is None

    reopened = cellSegTrack(source, str(results))
    reopened.load()
    assert len(calls) == 2 and reopened._seg_args["model"] is None
    assert reopened.analysis_channel == 1 and len(reopened.jitcells) == 2
    for cell in reopened.jitcells:
        pixels = np.argwhere(expected == cell.label + 1)[:, ::-1]
        for mask in cell.masks[0]:
            np.testing.assert_array_equal(mask, pixels)
    check_caches(reopened.jitcells, images[None, :, 1], "weighted_centroid")
    assert source.read_bytes() == original
