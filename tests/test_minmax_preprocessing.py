from pathlib import Path
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import Mock, patch
from weakref import ref

import numpy as np
import pytest
import tifffile
from numba.typed import List
from scipy.ndimage import gaussian_filter, median_filter

from qlivecell import cellSegTrack
from qlivecell.celltrack.celltrack import get_labels_centers
from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args, preprocess_image, preprocess_planes,
)
from qlivecell.celltrack.core.tools.save_tools import save_metadata
from test_cell_discontinuities import check_caches


def settings(scope="plane"):
    return {"method": "minmax_normalizer", "scope": scope}


@pytest.mark.parametrize("dtype,out", [
    (np.bool_, np.float32), (np.uint8, np.float32), (np.uint16, np.float32),
    (np.int8, np.float32), (np.int16, np.float32), (np.int32, np.float64),
    (np.uint32, np.float64), (np.int64, np.float64), (np.uint64, np.float64),
    (np.float16, np.float32), (np.float32, np.float32), (np.float64, np.float64),
])
def test_values_dtype_and_independence(dtype, out):
    image = np.array([[[0, 1, 1, 0]], [[1, 1, 1, 1]]], dtype=dtype)
    if dtype != np.bool_:
        image[0, 0] = [14, 16, 22, 18]
    original = image.copy()
    actual = preprocess_image(image, check_preprocessing_args([settings()]))
    expected = [0, 1, 1, 0] if dtype == np.bool_ else [0, .25, 1, .5]
    assert actual.dtype == out and not np.shares_memory(actual, image)
    np.testing.assert_array_equal(actual[:, 0], [expected, [0, 0, 0, 0]])
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize("dtype,values", [
    (np.uint64, [2**64-5, 2**64-4, 2**64-1]),
    (np.int64, [-(2**63), -(2**63)+1, -(2**63)+4]),
    (np.int64, [-(2**63), 0, 2**63-1]),
    (np.int32, [-(2**31), 0, 2**31-1]),
    (np.float64, [2**53, 2**53+2, 2**53+8]),
    (np.float32, [2**24, 2**24+2, 2**24+8]),
])
def test_extreme_and_offset_values(dtype, values):
    expected = [float(Fraction(int(x)-int(values[0]), int(values[-1])-int(values[0]))) for x in values]
    image = np.array(values, dtype=dtype).reshape(1, 1, 1, 3)
    ops = check_preprocessing_args([settings("volume")])
    np.testing.assert_array_equal(preprocess_image(image, ops).ravel(), expected)
    np.testing.assert_array_equal(list(preprocess_planes(image, [0], ops))[0].ravel(), expected)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_subnormal_and_opposite_extreme_values(dtype):
    tiny = np.nextafter(dtype(0), dtype(1))
    big = np.finfo(dtype).max
    image = np.array([[[0, tiny, 2*tiny]], [[-big, 0, big]], [[-3, -2, -1]]], dtype=dtype)
    with np.errstate(divide="raise", over="raise", invalid="raise"):
        result = preprocess_image(image, check_preprocessing_args([settings()]))
    np.testing.assert_array_equal(result[:, 0], [[0, .5, 1]]*3)


@pytest.mark.parametrize("channel_selection", [None, [1, 0, 1, 2]])
def test_plane_volume_and_signed_affine_scaling(channel_selection):
    stack = np.array([[[[-2, 0, 2]], [[20, 22, 24]], [[0, 0, 0]]],
                      [[[2, 4, 6]], [[24, 26, 28]], [[0, 0, 0]]]], np.int16)
    selected = slice(None) if channel_selection is None else channel_selection
    plane = np.array([[[[0, .5, 1]], [[0, .5, 1]], [[0, 0, 0]]]]*2)
    volume = np.array([[[[0, .25, .5]], [[0, .25, .5]], [[0, 0, 0]]],
                       [[[.5, .75, 1]], [[.5, .75, 1]], [[0, 0, 0]]]])
    for scope, expected in (("plane", plane), ("volume", volume)):
        ops = check_preprocessing_args([settings(scope)])
        for image in (stack, 5*stack - 80):
            np.testing.assert_array_equal(preprocess_image(image[:, selected], ops), expected[:, selected])
            np.testing.assert_array_equal(list(preprocess_planes(image, channel_selection, ops)), expected[:, selected])


def test_outlier_sets_endpoint():
    image = np.array([[[0, 5, 10, 10], [0, 5, 10, 100]]], dtype=np.float64)
    ops = check_preprocessing_args([settings()])
    np.testing.assert_array_equal(preprocess_image(image, ops), [[[0, .05, .1, .1], [0, .05, .1, 1]]])
    np.testing.assert_array_equal(preprocess_image(-image, ops), [[[1, .95, .9, .9], [1, .95, .9, 0]]])


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_rejected_before_streamed_volume_yields(value):
    stack = np.ones((2, 1, 2, 2))
    stack[-1, 0, 0, 0] = value
    ops = check_preprocessing_args([settings("volume")])
    with pytest.raises(ValueError, match="finite"):
        preprocess_image(stack, ops)
    with pytest.raises(ValueError, match="finite"):
        next(preprocess_planes(stack, [0], ops))


@pytest.mark.parametrize("dtype", [np.complex64, object])
def test_unsupported_dtype(dtype):
    with pytest.raises(TypeError, match="dtype"):
        preprocess_image(np.ones((1, 2, 2), dtype=dtype), check_preprocessing_args([settings()]))


def test_volume_minmax_is_streamed():
    stack = np.arange(60, dtype=np.uint16).reshape(2, 2, 3, 5)
    ops = check_preprocessing_args([settings("volume")])
    with patch("qlivecell.celltrack.core.segmentation.preprocessing.minmax_normalizer") as normalize_full:
        actual = list(preprocess_planes(stack, [1, 0, 1], ops))
        normalize_full.assert_not_called()
    np.testing.assert_array_equal(actual, preprocess_image(stack[:, [1, 0, 1]], ops))


@pytest.mark.parametrize("sequence", [
    ("gaussian", "volume"), ("median", "volume"), ("background", "volume"),
    ("volume", "gaussian", "plane"), ("plane", "volume", "volume"), ("volume", "volume"),
])
def test_sequence(sequence):
    stack = np.random.default_rng(42).integers(20, 120, (3, 2, 7, 9), dtype=np.uint16)
    expected = stack[:, [1, 0, 1]]
    options = []
    for method in sequence:
        if method == "gaussian":
            options.append(dict(method=method, scope="plane", sigma=1, sigma_units="px"))
            expected = gaussian_filter(expected, (0, 0, 1, 1), output=np.float32)
        elif method == "median":
            options.append(dict(method=method, scope="plane", radius=1, radius_units="px"))
            expected = median_filter(expected, (1, 1, 3, 3))
        elif method == "background":
            options.append(dict(method="gaussian_background", scope="plane", sigma=1, sigma_units="px"))
            expected = expected - gaussian_filter(expected, (0, 0, 1, 1), output=np.float64)
        else:
            options.append(settings(method))
            axes = (0, 2, 3) if method == "volume" else (2, 3)
            dtype = np.float64 if expected.dtype == np.float64 else np.float32
            low = expected.min(axis=axes, keepdims=True).astype(dtype)
            high = expected.max(axis=axes, keepdims=True).astype(dtype)
            expected = (expected - low) / (high - low)
    ops = check_preprocessing_args(options)
    np.testing.assert_array_equal(preprocess_image(stack[:, [1, 0, 1]], ops), expected)
    np.testing.assert_array_equal(list(preprocess_planes(stack, [1, 0, 1], ops)), expected)


def test_invalid_config_before_inference_and_saved_result_modification(tmp_path):
    source = tmp_path / "source.ome.tif"
    tifffile.imwrite(source, np.full((2, 7, 9), 100, dtype=np.uint16), ome=True,
                     photometric="minisblack", metadata={"axes": "TYX"})
    source_bytes = source.read_bytes()
    results = tmp_path / "results"
    raster = np.zeros((7, 9), dtype=np.uint16)
    raster[1:4, 2:5] = 1
    predict = Mock(return_value=(raster, {}))
    segmentation = dict(method="stardist2D", model=SimpleNamespace(predict_instances=predict))
    tracker = cellSegTrack(source, str(results), segmentation_args=segmentation)
    tracker.segment()
    predict.reset_mock()
    before = {path.relative_to(results): path.read_bytes() for path in results.rglob("*") if path.is_file()}
    assert (results / "0.npy").is_file() and (results / "metadata.json").is_file()
    for outdir in (results, tmp_path / "new-results"):
        with pytest.raises(ValueError, match="scope"):
            cellSegTrack(source, str(outdir), segmentation_args=segmentation,
                         preprocessing_args=[settings("time")])
    predict.assert_not_called()
    assert not (tmp_path / "new-results").exists()
    assert before == {path.relative_to(results): path.read_bytes() for path in results.rglob("*") if path.is_file()}
    assert source.read_bytes() == source_bytes


@pytest.mark.parametrize("method", ["stardist2D", "stardist3D", "cellpose2D", "cellpose3D"])
@pytest.mark.parametrize("scope", ["plane", "volume"])
def test_minmax_adapter_preserves_native_tracks(tmp_path, method, scope):
    volume = method.endswith("3D")
    stardist = method.startswith("stardist")
    t, z, y, x = np.indices((2, 3, 8, 11))
    analysis = 100 + x + 5*y + 100*z
    analysis[:, :, 0, 0] = 0
    bright = 2000 + (x > 5)*2000 + 500*t
    bright[0, 1, 2, 3] = 50000
    native = np.stack((np.zeros_like(analysis), analysis, bright), axis=2).astype(np.uint16)
    source = tmp_path / "source.ome.tif"
    tifffile.imwrite(source, native, ome=True, photometric="minisblack", metadata={"axes":"TZCYX"})
    before = source.read_bytes()
    signal = native[:, :, 2].astype(np.float32)
    axes = (-2, -1) if scope == "plane" else (1, 2, 3)
    low = np.min(signal, axis=axes, keepdims=True)
    high = np.max(signal, axis=axes, keepdims=True)
    expected = (signal - low) / (high - low)
    geometry = np.zeros((8, 11), dtype=np.uint16)
    geometry[2:5, 3:6] = 1
    geometry[3, 4] = 0
    raster = np.stack([geometry]*3) if volume else geometry.copy()
    if not volume:
        raster[0, 0] = 6  # A separate zero-signal cell on the first plane.
    calls = []

    def infer(image, axes=None, **kwargs):
        assert all(previous() is None for previous in calls)
        if volume:
            wanted = expected[len(calls)]
        else:
            frame, plane = divmod(len(calls), 3)
            wanted = expected[frame][plane]
        if volume:
            np.testing.assert_array_equal(image[:, 0], wanted)
            np.testing.assert_array_equal(image[:, 1], 0)
            np.testing.assert_array_equal(image[:, 2], wanted)
        else:
            np.testing.assert_array_equal(image[0], wanted)
            np.testing.assert_array_equal(image[1], 0)
            np.testing.assert_array_equal(image[2], wanted)
        assert image.dtype == np.float32 and not np.shares_memory(image, tracker.hyperstack)
        if stardist:
            assert axes == ("ZCYX" if volume else "CYX")
        else:
            assert kwargs["channel_axis"] == (1 if volume else 0)
            assert kwargs.get("z_axis") == (0 if volume else None)
        calls.append(ref(image))
        image.fill(0)
        return raster if volume or plane == 0 else geometry, {}

    model = SimpleNamespace(predict_instances=infer) if stardist else SimpleNamespace(eval=infer)
    results = tmp_path / "results"
    batch = {"batch_size": 1, "batch_overlap": 0}
    tracker = cellSegTrack(source, str(results),
                           segmentation_args=dict(method=method, model=model, input_channels=[2, 0, 2]),
                           preprocessing_args=[settings(scope)],
                           analysis_channel=1, calibration={"voxel_size_um": (1.5, .3, .2)},
                           batch_args=batch, concatenation3D_args={"do_3Dconcatenation": False})
    tracker.segment()
    saved = raster
    if not volume:
        saved = np.stack([geometry, 3 * geometry, 4 * geometry])
        saved[0, 0, 0] = 2
    for t in range(2):
        np.testing.assert_array_equal(np.load(results / f"{t}.npy"), saved)
    seen = 2 if volume else 6
    assert len(calls) == seen and all(previous() is None for previous in calls)
    with patch("qlivecell.celltrack.celltrack.get_labels_centers", wraps=get_labels_centers) as measure:
        tracker.track()
    results = Path(tracker.path_to_save)
    for t, call in enumerate(measure.call_args_list):
        np.testing.assert_array_equal(call.args[0], native[t:t + 2, :, 1])
    tracker.load()
    tracker.apoptotic_events.append(List([int(tracker.jitcells[0].label), 0]))
    tracker.store_metadata()
    save_metadata(tracker.metadata, tracker.path_to_save)
    tracked = [np.load(results / f"{t}.npy") for t in range(2)]
    np.testing.assert_array_equal(tracked[0], tracked[1])
    np.testing.assert_array_equal(tracked[0] != 0, saved != 0)

    with patch("qlivecell.celltrack.core.segmentation.preprocessing.minmax_normalizer") as execute:
        reopened = cellSegTrack(source, str(results), batch_args=batch)
        reopened.load()
        for t in (1, 0):
            reopened.set_batch(batch_number=t, force=True, plotting=False)
            np.testing.assert_array_equal(reopened.hyperstack, native[t:t+1])
            check_caches(reopened.jitcells, native[t:t+1, :, 1], "weighted_centroid")
            np.testing.assert_array_equal(np.load(results / f"{t}.npy"), tracked[t])
            for cell in reopened.jitcells:
                for z, mask in zip(cell.zs[0], cell.masks[0]):
                    expected_mask = np.argwhere(tracked[t][z] == cell.label + 1)[:, ::-1]
                    np.testing.assert_array_equal(mask, expected_mask)
        execute.assert_not_called()
    assert [list(event) for event in reopened.apoptotic_events] == [list(tracker.apoptotic_events[0])]
    assert len(calls) == seen and source.read_bytes() == before


@pytest.mark.parametrize("args", [
    {"method": "minmax_normalizer"}, settings("time"), dict(settings(), clip=True),
])
def test_configuration_contract(args):
    with pytest.raises(ValueError, match="scope|Unknown"):
        check_preprocessing_args([args])
