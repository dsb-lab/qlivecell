import json
import subprocess
import sys
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.segmentation.channel_transforms import channel_combination
from qlivecell.celltrack.core.segmentation.preprocessing import check_preprocessing_args
from qlivecell.celltrack.core.segmentation.segmentation import (
    cell_segmentation3D, check_segmentation_args, fill_segmentation_args,
)


def microsam_args(**options):
    pair = (Lock(), SimpleNamespace(initialize=Mock(), generate=Mock()))
    return dict(method="microsam2D", model=pair, input_channels=[0], **options)


def patch_microsam(infer):
    module = SimpleNamespace(automatic_instance_segmentation=infer)
    return patch.dict(sys.modules, {"micro_sam.v2.automatic_segmentation": module})


def test_microsam_retains_the_initialized_pair():
    options = microsam_args()
    check_segmentation_args(options)
    args, method_args = fill_segmentation_args(options)
    assert args["model"] is options["model"]
    assert args["input_channels"] == [0]
    assert len(method_args) == 9 and all(value is None for value in method_args.values())


@pytest.mark.parametrize("model", [None, [], (), (object(),), (object(), object(), object()),
                                   (None, SimpleNamespace(initialize=Mock(), generate=Mock())),
                                   (object(), None), (object(), SimpleNamespace(generate=Mock())),
                                   (object(), SimpleNamespace(initialize=Mock())),
                                   (object(), SimpleNamespace(initialize=True, generate=Mock()))])
def test_microsam_rejects_invalid_pairs(model):
    options = dict(method="microsam2D", model=model)
    check_segmentation_args(options)
    with pytest.raises(TypeError, match="preloaded .*predictor, segmenter.* pair"):
        fill_segmentation_args(options)


def test_microsam_requires_a_model_and_rejects_unknown_methods():
    with pytest.raises(Exception, match="no model provided"):
        check_segmentation_args(dict(method="microsam2D"))
    with pytest.raises(Exception, match="invalid segmentation method"):
        check_segmentation_args(dict(microsam_args(), method="microsam4D"))


@pytest.mark.parametrize("key", ["embedding_path", "output_path", "output_mode", "tile_shape"])
def test_microsam_rejects_unexposed_upstream_options(key):
    with pytest.raises(Exception, match=f"key {key}"):
        fill_segmentation_args(microsam_args(**{key: "unused"}))


@pytest.mark.parametrize("supplied, expected", [
    ({}, {}),
    ({"min_size": None, "with_background": None}, {}),
    ({"foreground_threshold": .6, "density_threshold": 22, "min_size": 9},
     {"foreground_threshold": .6, "density_threshold": 22, "min_size": 9}),
    ({"min_object_size": 0, "max_object_size": 63, "with_background": False},
     {"min_object_size": 0, "max_object_size": 63, "with_background": False}),
    ({"foreground_threshold": .7, "candidate_threshold": 2, "score_threshold": 0., "max_overlap": 0.},
     {"foreground_threshold": .7, "candidate_threshold": 2, "score_threshold": 0., "max_overlap": 0.}),
])
def test_microsam_forwards_arguments_without_overriding_defaults(supplied, expected):
    options = microsam_args(**supplied)
    original_options = options.copy()
    args, method_args = fill_segmentation_args(options)
    original_method_args = method_args.copy()
    stack = np.arange(30, dtype=np.uint16).reshape(1, 1, 5, 6)

    def infer(predictor, segmenter, plane, **kwargs):
        assert predictor is options["model"][0] and segmenter is options["model"][1]
        np.testing.assert_array_equal(plane, stack[0, 0])
        assert plane.dtype == stack.dtype
        assert kwargs == dict(ndim=2, verbose=False, **expected)
        return np.zeros(plane.shape, dtype=np.uint32)

    with patch_microsam(infer):
        outlines, masks, labels = cell_segmentation3D(stack, args, method_args)
    assert outlines == masks == [[]] and labels is None
    assert options == original_options and method_args == original_method_args
    options["model"][1].initialize.assert_not_called()
    options["model"][1].generate.assert_not_called()


@pytest.mark.parametrize("shape, message", [((1, 2, 5, 6), "one prepared input channel"),
                                           ((1, 4, 5, 6), "one prepared input channel"),
                                           ((1, 1, 1, 6), "at least two pixels"),
                                           ((1, 1, 5, 1), "at least two pixels")])
def test_microsam_rejects_unsupported_prepared_axes(shape, message):
    args, method_args = fill_segmentation_args(microsam_args())
    infer = Mock()
    with patch_microsam(infer), pytest.raises(ValueError, match=message):
        cell_segmentation3D(np.ones(shape), args, method_args)
    infer.assert_not_called()


@pytest.mark.parametrize("same_reference", [False, True])
def test_microsam_protects_source_views_and_visits_each_plane(same_reference):
    frames = np.arange(360, dtype=np.uint16).reshape(2, 2, 3, 5, 6)
    original = frames.copy()
    reference = frames if same_reference else frames + 100
    native = reference.copy()
    seen = []

    def infer(predictor, segmenter, plane, **kwargs):
        t, z = divmod(len(seen), 2)
        np.testing.assert_array_equal(plane, original[t, z, 2])
        assert not np.shares_memory(plane, frames) and not np.shares_memory(plane, reference)
        seen.append(1)
        plane.fill(0)
        return np.zeros(plane.shape, dtype=np.uint32)

    args, method_args = fill_segmentation_args(dict(microsam_args(), input_channels=[2]))
    with patch_microsam(infer):
        for t in range(2):
            _, masks, _ = cell_segmentation3D(frames[t], args, method_args, reference=reference[t],
                                               analysis_channel=1, channel_selection=[2], time_index=t)
            assert masks == [[], []]
    assert len(seen) == 4
    np.testing.assert_array_equal(frames, original)
    np.testing.assert_array_equal(reference, native)


def test_microsam_reuses_an_independent_ordered_combination():
    stack = np.broadcast_to(np.array([2, 5, 8], dtype=np.float32)[None, :, None, None],
                            (1, 3, 5, 6)).copy()
    original = stack.copy()
    operations = check_preprocessing_args([
        dict(method="intensity_clip", scope="plane", lower=0, upper=6),
        dict(method="channel_combination", scope="plane", weights=[3, 2]),
    ], input_channels=[2, 0], channel_count=3)
    prepared = []

    def combine(plane, weights):
        prepared.append(channel_combination(plane, weights))
        return prepared[-1]

    def infer(predictor, segmenter, plane, **kwargs):
        assert plane.shape == (5, 6) and np.shares_memory(plane, prepared[0])
        np.testing.assert_array_equal(plane, 22)
        plane.fill(0)
        return np.zeros(plane.shape, dtype=np.uint32)

    args, method_args = fill_segmentation_args(dict(microsam_args(), input_channels=[2, 0]))
    with patch("qlivecell.celltrack.core.segmentation.preprocessing.channel_combination", side_effect=combine), \
            patch_microsam(infer):
        cell_segmentation3D(stack, args, method_args, channel_selection=[2, 0], preprocessing_args=operations)
    np.testing.assert_array_equal(stack, original)


@pytest.mark.parametrize("raster, message", [
    ([{"segmentation": np.zeros((5, 6))}], "matching YX"),
    (np.zeros((1, 5, 6), dtype=np.uint32), "matching YX"),
    (np.zeros((6, 5), dtype=np.uint32), "matching YX"),
    (np.zeros((5, 6), dtype=np.float32), "integer YX"),
    (np.full((5, 6), .5), "integer YX"),
    (np.ones((5, 6), dtype=bool), "integer YX"),
    (np.full((5, 6), -1, dtype=np.int16), "non-negative integers"),
])
def test_microsam_rejects_invalid_rasters(raster, message):
    args, method_args = fill_segmentation_args(microsam_args())
    with patch_microsam(Mock(return_value=raster)), pytest.raises(ValueError, match=message):
        cell_segmentation3D(np.ones((1, 1, 5, 6)), args, method_args)


def test_microsam_validates_negative_working_labels_before_native_sampling():
    args, method_args = fill_segmentation_args(microsam_args())
    operations = check_preprocessing_args([
        dict(method="spatial_resampling", scope="plane", scale=2),
    ], spatial_shape=(1, 5, 6), segment3D=False)
    raster = np.zeros((10, 12), dtype=np.int16)
    raster[0, 0] = -1
    with patch_microsam(Mock(return_value=raster)), pytest.raises(ValueError, match="non-negative integers"):
        cell_segmentation3D(np.ones((1, 1, 5, 6)), args, method_args, preprocessing_args=operations)


def test_microsam_preserves_native_masks_without_the_legacy_intensity_gate():
    stack = np.zeros((1, 1, 6, 7), dtype=np.uint16)
    stack[0, 0, 0, 0] = 65_000
    native = np.zeros((6, 7), dtype=np.uint32)
    native[1:4, 1:4] = 7
    native[2, 2] = 0
    native[4, 4] = 7
    native[4:6, 5:7] = 80_000
    working = np.repeat(np.repeat(native, 2, axis=0), 2, axis=1)
    working[0, 0] = 13
    args, method_args = fill_segmentation_args(microsam_args(min_size=16))
    operations = check_preprocessing_args([
        dict(method="spatial_resampling", scope="plane", scale=2),
    ], spatial_shape=(1, 6, 7), segment3D=False)

    def infer(predictor, segmenter, plane, **kwargs):
        assert plane.shape == (12, 14) and kwargs["min_size"] == 16
        return working

    with patch_microsam(infer), pytest.warns(UserWarning, match="dropped 1"):
        outlines, masks, labels = cell_segmentation3D(stack, args, method_args, preprocessing_args=operations)
    assert labels is None and len(outlines[0]) == len(masks[0]) == 2
    for label, mask in zip([7, 80_000], masks[0]):
        np.testing.assert_array_equal(mask, np.argwhere(native == label)[:, ::-1])


def test_microsam_saves_and_reopens_native_masks_without_importing_the_backend(tmp_path):
    images = np.full((2, 1, 10, 12), 9, dtype=np.uint16)
    source = tmp_path / "source.ome.tif"
    tifffile.imwrite(source, images, ome=True, photometric="minisblack", metadata={"axes": "ZCYX"})
    original = source.read_bytes()
    native = np.zeros((10, 12), dtype=np.uint32)
    native[1:4, 1:5] = 1
    native[2, 2] = 0
    native[5, 2] = 1
    native[6:8, 8:10] = 2
    working = np.repeat(np.repeat(native, 2, axis=0), 2, axis=1)
    infer = Mock(return_value=working)
    results = tmp_path / "results"
    options = microsam_args()
    with patch_microsam(infer):
        tracker = cellSegTrack(source, str(results), segmentation_args=options,
                               preprocessing_args=[dict(method="spatial_resampling", scope="plane", scale=2)],
                               concatenation3D_args={"distance_th_units": "px", "distance_th": 2})
        tracker.run()
    assert infer.call_count == 2 and tracker._seg_args["model"] is options["model"]
    np.testing.assert_array_equal(tracker.hyperstack[0], images)
    np.testing.assert_array_equal(np.load(results / "0.npy"), [native, native])
    saved = json.loads((results / "metadata.json").read_text())["args"]["seg_args"]
    assert saved["method"] == "microsam2D" and saved["model"] is None
    assert source.read_bytes() == original

    subprocess.run([sys.executable, "-B", "-c", """
import sys
from pathlib import Path

import numpy as np

sys.modules['micro_sam'] = None
from qlivecell import cellSegTrack

source, results = sys.argv[1:]
reopened = cellSegTrack(Path(source), results)
reopened.load()
expected = np.load(Path(results) / '0.npy')
assert reopened._seg_args['model'] is None
assert len(reopened.jitcells) == 2
for cell in reopened.jitcells:
    for z, mask in enumerate(cell.masks[0]):
        np.testing.assert_array_equal(mask, np.argwhere(expected[z] == cell.label + 1)[:, ::-1])
assert not any(name.startswith('micro_sam.') for name in sys.modules)
""", str(source), str(results)], check=True)


def test_qlivecell_import_and_existing_dispatch_do_not_require_microsam():
    subprocess.run([sys.executable, "-B", "-c", """
import sys
import numpy as np

sys.modules['micro_sam'] = None
from qlivecell.celltrack.core.segmentation.segmentation import cell_segmentation3D, fill_segmentation_args

image = np.zeros((1, 1, 5, 6), dtype=np.uint16)
image[0, 0, 1:4, 2:5] = 10
args, method_args = fill_segmentation_args(dict(method='watershed2D', threshold=5))
_, masks, _ = cell_segmentation3D(image, args, method_args)
assert len(masks[0]) == 1 and len(masks[0][0]) == 9
assert not any(name.startswith('micro_sam.') for name in sys.modules)
"""], check=True)
