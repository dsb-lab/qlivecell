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
from qlivecell.celltrack.core.segmentation.preprocessing import check_preprocessing_args, preprocess_image
from qlivecell.celltrack.core.segmentation.segmentation import (
    cell_segmentation3D, check_segmentation_args, fill_segmentation_args,
)
from qlivecell.celltrack.core.segmentation.spatial_resampling import resample_image


class AIS:
    initialize = Mock()
    generate = Mock()


class TiledAIS(AIS):
    pass


def patch_microsam(infer):
    return patch.dict(sys.modules, {
        "micro_sam.v2.automatic_segmentation": SimpleNamespace(automatic_instance_segmentation=infer),
        "micro_sam.v2.instance_segmentation": SimpleNamespace(
            UniSAM2InstanceSegmentation=AIS, TiledUniSAM2InstanceSegmentation=TiledAIS),
    })


def microsam_args(**kwargs):
    return dict({"method": "microsam3D", "model": (Lock(), AIS()), "input_channels": [0]}, **kwargs)


@pytest.mark.parametrize("options, expected", [
    ({}, {}),
    (dict(sigma_units="px"), {}),
    (dict(sigma_units="um"), dict(spacing=(2, 1, 1))),
    (dict(foreground_threshold=None, density_threshold=None, min_size=None, sigma=None, tile_shape=None, halo=None), {}),
    (dict(sigma=None, sigma_units="um", tile_shape=None, halo=None), dict(spacing=(2, 1, 1))),
    (dict(foreground_threshold=.4, density_threshold=24, min_size=3, sigma=.7, tile_shape=(2, 3, 4), halo=(0, 2, 1)),
     dict(foreground_threshold=.4, density_threshold=24, min_size=3, sigma=.7, tile_shape=(2, 3, 4), halo=(0, 2, 1))),
    (dict(sigma_units="um", sigma=0., min_size=0, tile_shape=[2, 3, 4], halo=None),
     dict(spacing=(2, 1, 1), sigma=0., min_size=0, tile_shape=[2, 3, 4])),
    (dict(halo=(0, 1, 2)), dict(halo=(0, 1, 2))),
])
def test_volume_arguments_reach_upstream_without_changing_defaults(options, expected):
    options = microsam_args(**options)
    original_options = options.copy()
    check_segmentation_args(options)
    args, kwargs = fill_segmentation_args(options)
    assert kwargs["sigma_units"] == options.get("sigma_units", "px")
    original_kwargs = kwargs.copy()
    stack = np.arange(60, dtype=np.uint16).reshape(2, 1, 5, 6)
    original = stack.copy()

    def infer(predictor, segmenter, volume, **forwarded):
        assert predictor is options["model"][0] and segmenter is options["model"][1]
        np.testing.assert_array_equal(volume, original[:, 0])
        assert volume.dtype == original.dtype and not np.shares_memory(volume, stack)
        assert forwarded == dict(ndim=3, verbose=False, **expected)
        volume.fill(0)
        return np.zeros(volume.shape, dtype=np.uint32)

    with patch_microsam(infer), patch("qlivecell.celltrack.core.segmentation.segmentation.resample_image") as resample:
        outlines, masks, labels = cell_segmentation3D(stack, args, kwargs, voxel_size=(2, 1, 1))
    resample.assert_not_called()
    assert outlines == masks == labels == [[], []]
    assert options == original_options and kwargs == original_kwargs
    np.testing.assert_array_equal(stack, original)


@pytest.mark.parametrize("voxel_size", [(None, None, None), (None, .5, .5), (.5, .5, .5), (2, 1, .7)])
def test_pixel_sigma_is_independent_of_calibration(voxel_size):
    stack = np.arange(60).reshape(2, 1, 5, 6)
    args, kwargs = fill_segmentation_args(microsam_args(sigma=.25, sigma_units="px"))
    infer = Mock(return_value=np.zeros((2, 5, 6), dtype=np.uint16))
    with patch_microsam(infer):
        cell_segmentation3D(stack, args, kwargs, voxel_size=voxel_size)
    assert infer.call_args.kwargs == dict(ndim=3, verbose=False, sigma=.25)
    np.testing.assert_array_equal(infer.call_args.args[2], stack[:, 0])


@pytest.mark.parametrize("voxel_size, operation, working, expected", [
    ((.5, .5, .5), None, (5, 31, 37), (.5, .5, .5)),
    ((2., .5, .75), None, (5, 31, 37), (2., .5, .75)),
    ((2., .5, .75), dict(method="spatial_resampling", scope="plane", target_spacing_um=.4),
     (5, 39, 69), (2., 15.5/39, 27.75/69)),
    ((2., .5, .75), dict(method="spatial_resampling", scope="volume", scale=(1.5, 1.25, 1.875)),
     (8, 39, 69), (10/8, 15.5/39, 27.75/69)),
    ((2., .5, .75), dict(method="isotropization", scope="volume", target_spacing_um=.8),
     (13, 19, 35), (10/13, 15.5/19, 27.75/35)),
])
def test_physical_sigma_uses_achieved_spacing(voxel_size, operation, working, expected):
    shape = (5, 31, 37)
    operations = check_preprocessing_args([operation], spatial_shape=shape, voxel_size=voxel_size,
                                          segment3D=True) if operation else ()
    args, kwargs = fill_segmentation_args(microsam_args(sigma_units="um"))
    stack = np.arange(np.prod(shape), dtype=np.uint16).reshape((5, 1, 31, 37))
    prepared = resample_image(stack, working) if operation else stack
    infer = Mock(return_value=np.zeros(working, dtype=np.uint16))
    with patch_microsam(infer), patch("qlivecell.celltrack.core.segmentation.segmentation.resample_image",
                                      wraps=resample_image) as resample:
        cell_segmentation3D(stack, args, kwargs, voxel_size=voxel_size,
                            preprocessing_args=operations)
    assert resample.call_count == int(operation is not None)
    assert infer.call_args.args[2].shape == working
    np.testing.assert_array_equal(infer.call_args.args[2], prepared[:, 0])
    assert infer.call_args.kwargs == dict(ndim=3, verbose=False, spacing=pytest.approx(expected))
    assert kwargs["sigma_units"] == "um" and "spacing" not in kwargs
    assert kwargs["sigma"] is None


@pytest.mark.parametrize("voxel_size, resample", [
    ((None, None, None), False), ((None, 1, 1), False), ((1, None, 1), False),
    ((1, 1, None), True), ((None, 1, 1), True), ((0, 1, 1), False), ((1, -1, 1), False),
    ((np.nan, 1, 1), False), ((1, 1, np.inf), False), ((1, 1), False),
])
def test_physical_sigma_rejects_incomplete_or_invalid_spacing(voxel_size, resample):
    args, kwargs = fill_segmentation_args(microsam_args(sigma_units="um"))
    operations = check_preprocessing_args([dict(method="spatial_resampling", scope="plane", scale=2)],
                                          spatial_shape=(2, 5, 6), voxel_size=voxel_size,
                                          segment3D=True) if resample else ()
    infer = Mock()
    with patch_microsam(infer), pytest.raises(ValueError, match="requires finite positive working-grid ZYX"):
        cell_segmentation3D(np.ones((2, 1, 5, 6)), args, kwargs, voxel_size=voxel_size,
                            preprocessing_args=operations)
    infer.assert_not_called()


@pytest.mark.parametrize("value", [None, "nm", "PX", True, 0, ["px"], np.array(["px", "um"])])
def test_volume_rejects_invalid_sigma_units(value):
    with pytest.raises(ValueError, match="sigma_units must be"):
        fill_segmentation_args(microsam_args(sigma_units=value))


@pytest.mark.parametrize("model", [None, [], (object(),), (None, AIS()), (object(), None)])
def test_volume_rejects_invalid_pairs(model):
    with pytest.raises(TypeError, match="preloaded .*pair"):
        fill_segmentation_args(microsam_args(model=model))


def test_volume_requires_a_model():
    with pytest.raises(Exception, match="no model provided"):
        check_segmentation_args(dict(method="microsam3D"))


@pytest.mark.parametrize("key", ["sigma", "sigma_units", "tile_shape", "halo"])
def test_plane_arguments_remain_unchanged(key):
    with pytest.raises(Exception, match=f"key {key}"):
        fill_segmentation_args(microsam_args(method="microsam2D", **{key: None}))


@pytest.mark.parametrize("key", ["spacing", "mode", "embedding_path"])
def test_volume_preserves_upstream_ownership_of_other_options(key):
    with pytest.raises(Exception, match=f"key {key}"):
        fill_segmentation_args(microsam_args(**{key: None}))


@pytest.mark.parametrize("shape, message", [((1, 1, 5, 6), "at least two prepared Z"),
                                           ((2, 1, 1, 6), "at least two pixels"),
                                           ((2, 1, 5, 1), "at least two pixels"),
                                           ((2, 2, 5, 6), "one prepared input channel")])
def test_volume_rejects_wrong_prepared_axes(shape, message):
    args, kwargs = fill_segmentation_args(microsam_args())
    infer = Mock()
    with patch_microsam(infer), pytest.raises(ValueError, match=message):
        cell_segmentation3D(np.ones(shape), args, kwargs)
    infer.assert_not_called()


@pytest.mark.parametrize("name, base", [("AMG", object), ("APG2D", AIS), ("APG3D", AIS)])
def test_native_volume_rejects_other_engines(name, base):
    generator = type(name, (base,), {"initialize": Mock(), "generate": Mock()})()
    args, kwargs = fill_segmentation_args(microsam_args(model=(Lock(), generator)))
    infer = Mock()
    with patch_microsam(infer), pytest.raises(TypeError, match="segmentation_mode='ais'"):
        cell_segmentation3D(np.ones((2, 1, 5, 6)), args, kwargs)
    infer.assert_not_called()


def test_channel_combination_prepares_one_ordered_volume_and_accepts_pretiled_ais():
    stack = np.arange(180, dtype=np.uint16).reshape(2, 3, 5, 6)
    original = stack.copy()
    args, kwargs = fill_segmentation_args(microsam_args(input_channels=[2, 0], model=(Lock(), TiledAIS())))
    operations = check_preprocessing_args([dict(method="channel_combination", scope="plane", weights=[2, .5])],
                                          input_channels=[2, 0], channel_count=3)

    prepared = []

    def preprocess(*args, **kwargs):
        prepared.append(preprocess_image(*args, **kwargs))
        return prepared[-1]

    def infer(predictor, segmenter, volume, **kwargs):
        assert np.shares_memory(volume, prepared[0])
        np.testing.assert_array_equal(volume, 2.*original[:, 2] + .5*original[:, 0])
        volume.fill(0)
        return np.zeros(volume.shape, dtype=np.uint32)

    with patch_microsam(infer), patch("qlivecell.celltrack.core.segmentation.segmentation.preprocess_image",
                                      side_effect=preprocess):
        cell_segmentation3D(stack, args, kwargs, reference=stack, channel_selection=[2, 0],
                            analysis_channel=1, preprocessing_args=operations)
    np.testing.assert_array_equal(stack, original)


@pytest.mark.parametrize("raster, message", [
    (np.zeros((2, 1, 5, 6), dtype=np.uint32), "matching ZYX"),
    (np.zeros((2, 6, 5), dtype=np.uint32), "matching ZYX"),
    (np.ones((2, 5, 6), dtype=bool), "integer ZYX"),
    (np.ones((2, 5, 6), dtype=np.float32), "integer ZYX"),
    (np.full((2, 5, 6), -1, dtype=np.int16), "non-negative integers"),
    (np.full((2, 5, 6), 65_536, dtype=np.uint32), "capacity exceeded"),
])
def test_volume_rejects_invalid_rasters(raster, message):
    args, kwargs = fill_segmentation_args(microsam_args())
    with patch_microsam(Mock(return_value=raster)), pytest.raises((ValueError, OverflowError), match=message):
        cell_segmentation3D(np.ones((2, 1, 5, 6)), args, kwargs)


def test_volume_rejects_a_negative_label_even_if_it_would_be_unsampled():
    args, kwargs = fill_segmentation_args(microsam_args())
    operations = check_preprocessing_args([dict(method="spatial_resampling", scope="volume", scale=2)],
                                          spatial_shape=(2, 5, 6), segment3D=True)
    raster = np.zeros((4, 10, 12), dtype=np.int16)
    raster[0, 0, 0] = -1
    with patch_microsam(Mock(return_value=raster)), pytest.raises(ValueError, match="non-negative integers"):
        cell_segmentation3D(np.ones((2, 1, 5, 6)), args, kwargs, preprocessing_args=operations)


def test_volume_preserves_nonconsecutive_model_ids_across_z():
    raster = np.zeros((3, 5, 6), dtype=np.uint32)
    raster[0, 1:4, 1:4] = 7
    raster[1:, 1:4, 1:4] = 65_535
    raster[2, 2, 2] = 0
    raster[2, 4, 5] = 65_535
    args, kwargs = fill_segmentation_args(microsam_args())
    with patch_microsam(Mock(return_value=raster)):
        _, masks, labels = cell_segmentation3D(np.ones((3, 1, 5, 6)), args, kwargs)
    assert labels == [[6], [65_534], [65_534]]
    for z, (mask,) in enumerate(masks):
        np.testing.assert_array_equal(mask, np.argwhere(raster[z] > 0)[:, ::-1])


def test_native_masks_and_volume_ids_reopen_without_microsam(tmp_path):
    source = tmp_path / "source.ome.tif"
    image = np.full((2, 3, 8, 9), 100, dtype=np.uint16)
    tifffile.imwrite(source, image, ome=True, photometric="minisblack", metadata={"axes": "TZYX"})
    source_bytes = source.read_bytes()
    native = np.zeros((3, 8, 9), dtype=np.uint32)
    native[[0, 2], 2:5, 2:5] = 7
    native[2, 3, 3] = 0
    native[2, 5, 6] = 7
    working = np.repeat(np.repeat(np.repeat(native, 2, axis=0), 2, axis=1), 2, axis=2)
    infer = Mock(side_effect=[working, np.zeros_like(working)])
    results = tmp_path / "results"
    options = microsam_args(min_size=100)
    with patch_microsam(infer):
        tracker = cellSegTrack(source, str(results), segmentation_args=options,
                               preprocessing_args=[dict(method="spatial_resampling", scope="volume", scale=2)])
        tracker.cell_segmentation()
    assert infer.call_count == 2 and tracker._seg_args["model"] is options["model"]
    assert infer.call_args.kwargs["min_size"] == 100
    np.testing.assert_array_equal(np.load(results / "0.npy"), native)
    assert not np.load(results / "1.npy").any()
    stored = json.loads((results / "info.json").read_text())["args"]["seg_args"]
    assert stored["method"] == "microsam3D" and stored["model"] is None
    assert source.read_bytes() == source_bytes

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
cell, = reopened.jitcells
assert list(cell.times) == [0] and list(cell.zs[0]) == [0, 2]
for z, mask in zip(cell.zs[0], cell.masks[0]):
    np.testing.assert_array_equal(mask, np.argwhere(expected[z] != 0)[:, ::-1])
assert not any(name.startswith('micro_sam.') for name in sys.modules)
""", str(source), str(results)], check=True)
