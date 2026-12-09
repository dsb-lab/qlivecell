from types import SimpleNamespace
from unittest.mock import Mock, patch
from weakref import ref

from csbdeep.utils import normalize
from numba.typed import List
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, median_filter
from skimage.restoration import ball_kernel, ellipsoid_kernel, rolling_ball
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.celltrack import get_labels_centers
from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args, preprocess_image, preprocess_planes,
)
from qlivecell.celltrack.core.segmentation.rolling_ball import _rolling_ball_kernel
from qlivecell.celltrack.core.tools.save_tools import save_CT_info
from test_cell_discontinuities import check_caches


def settings(**overrides):
    return dict(method="rolling_ball", scope="plane", radius=3, radius_units="px", kernel_height=8) | overrides


def reference(image, kernel):
    signal = image.astype(np.float64)
    return signal - rolling_ball(signal, kernel=kernel)


def test_rolling_ball_kernel_geometry():
    operations = check_preprocessing_args(
        [settings(scope="volume", radius=6., radius_units="um")], voxel_size=(1.5, .3, .2),
    )
    assert operations[0]["radius"] == (4, 20, 30)
    kernel = _rolling_ball_kernel((4, 20, 30), 8, (9, 41, 61))
    assert kernel.shape == (9, 41, 61)
    assert np.isfinite(kernel).sum() == 9889
    np.testing.assert_array_equal(kernel, ellipsoid_kernel((8, 40, 60), 8))
    np.testing.assert_array_equal(_rolling_ball_kernel((3., 3.), 3, (12, 12)), ball_kernel(3, 2))
    fractional = _rolling_ball_kernel((2.5, 3.75), 8, (10, 10))
    y, x = np.indices((5, 7))
    inside = 1 - ((y-2)/2.5)**2 - ((x-3)/3.75)**2
    np.testing.assert_allclose(fractional, np.where(inside >= 0, 8*np.sqrt(inside.clip(0)), np.inf), atol=1e-14)
    small = np.arange(6).reshape(2, 3)
    actual = preprocess_image(small[None], check_preprocessing_args([settings(radius=(2.5, 3.75))]))
    np.testing.assert_allclose(actual[0], reference(small, fractional), atol=1e-14)


@pytest.mark.parametrize("options,error", [
    ({"radius": None}, "radius"), ({"radius": (1, 2, 3)}, "YX order"),
    ({"radius": -1}, "nonnegative"), ({"radius": True}, "radius"),
    ({"kernel_height": None}, "kernel_height"), ({"kernel_height": 0}, "kernel_height"),
    ({"kernel_height": np.inf}, "kernel_height"), ({"scope": None}, "scope"),
    ({"radius_units": "nm"}, "radius_units"), ({"radius_units": "um"}, "voxel_size_um"),
    ({"padding": "reflect"}, "Unknown"),
])
def test_rolling_ball_rejects_bad_settings(options, error):
    with pytest.raises(ValueError, match=error):
        check_preprocessing_args([settings(**options)])


def test_inactive_axes_avoid_calibration_when_a_lateral_axis_is_active():
    values = np.array([10, 40, 15, 20, 45], dtype=np.uint16)
    stack = np.stack((values, 2*values), axis=0)[None, :, :, None]
    kwargs = dict(voxel_size=(None, .3, None), spatial_shape=(1, 5, 1), make_isotropic=True)
    ops = check_preprocessing_args([settings(scope="volume", radius=.45, radius_units="um")], **kwargs)
    assert ops[0]["radius"] == (0, 1.5, 0)
    kernel = 8*np.sqrt(1 - (np.arange(-1, 2)/1.5)**2)
    expected = np.stack([reference(values, kernel), reference(2*values, kernel)])[None, :, :, None]
    np.testing.assert_array_equal(preprocess_image(stack, ops), expected)
    np.testing.assert_array_equal(list(preprocess_planes(stack, [1, 0, 1], ops)), expected[:, [1, 0, 1]])
    with pytest.raises(ValueError, match="make_isotropic"):
        check_preprocessing_args([settings(scope="volume")], make_isotropic=True)
    ops = check_preprocessing_args([settings(scope="volume", radius=(.5, 2, 2))], make_isotropic=True)
    assert ops[0]["radius"] == (.5, 2, 2)


@pytest.mark.parametrize("options,shape", [
    pytest.param(settings(radius=(0, 0)), None, id="zero-plane"),
    pytest.param(settings(scope="volume", radius=(0, 0, 0)), None, id="zero-volume"),
    pytest.param(settings(radius=.999), (3, 5, 7), id="positive-subpixel"),
    pytest.param(settings(scope="volume", radius=.19, radius_units="um"), (4, 5, 7), id="subpixel-physical"),
    pytest.param(settings(radius=(3, .5)), (4, 1, 7), id="singleton-y"),
    pytest.param(settings(scope="volume", radius=(3, .25, 0)), (1, 5, 7), id="singleton-z"),
])
def test_rejects_centre_only_support_during_configuration(options, shape):
    with pytest.raises(ValueError, match="does not include neighbouring spatial samples"):
        check_preprocessing_args([options], spatial_shape=shape, voxel_size=(1.5, .3, .2))


@pytest.mark.parametrize("scope,stack_shape,radius", [
    ("plane", (3, 1, 1, 7), (2, .5)),
    ("volume", (1, 1, 5, 7), (2, .25, 0)),
])
def test_rejects_centre_only_support_when_shape_is_resolved_at_execution(scope, stack_shape, radius):
    ops = check_preprocessing_args([settings(scope=scope, radius=radius)])
    stack = np.ones(stack_shape, dtype=np.uint16)
    with pytest.raises(ValueError, match="does not include neighbouring spatial samples"):
        preprocess_image(stack, ops)
    with pytest.raises(ValueError, match="does not include neighbouring spatial samples"):
        next(preprocess_planes(stack, None, ops))


def test_centre_only_support_rejected_before_model_and_saved_results(tmp_path):
    source = tmp_path / "source.ome.tif"
    tifffile.imwrite(source, np.full((2, 7, 9), 100, dtype=np.uint16), ome=True,
                     photometric="minisblack", metadata={"axes": "TYX"})
    source_bytes = source.read_bytes()
    results = tmp_path / "results"
    raster = np.zeros((7, 9), dtype=np.uint16)
    raster[1:4, 2:5] = 1
    predict = Mock(return_value=(raster, {}))
    segmentation = dict(method="stardist2D", model=SimpleNamespace(predict_instances=predict))
    calibration = {"voxel_size_um": (1.5, .3, .2)}
    tracker = cellSegTrack(source, str(results), segmentation_args=segmentation, calibration=calibration)
    tracker.cell_segmentation()
    predict.reset_mock()
    before = {path.relative_to(results): path.read_bytes() for path in results.rglob("*") if path.is_file()}
    assert (results / "0.npy").is_file() and (results / "info.json").is_file()
    new_results = tmp_path / "new-results"
    for folder in (results, new_results):
        with pytest.raises(ValueError, match="does not include neighbouring spatial samples"):
            cellSegTrack(source, str(folder), segmentation_args=segmentation, calibration=calibration,
                         preprocessing_args=[settings(scope="volume", radius=(3, .5, 0))])

    predict.assert_not_called()
    assert not new_results.exists()
    assert before == {path.relative_to(results): path.read_bytes() for path in results.rglob("*") if path.is_file()}
    assert source.read_bytes() == source_bytes


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int16, np.int64, np.uint64, np.float16, np.float32, np.float64])
def test_precision_and_dtype(dtype):
    image = np.array([[[10, 40, 15]]], dtype=dtype)
    output = preprocess_image(image, check_preprocessing_args([settings()]))
    assert output.dtype == np.float64
    assert 29 < output[0, 0, 1] < 30
    np.testing.assert_allclose(output[0], reference(image[0], ellipsoid_kernel((6, 6), 8)), atol=1e-14)


@pytest.mark.parametrize("dtype,value", [(np.float32, np.nan), (np.float32, np.inf),
    (np.float64, -np.inf), (np.uint64, 2**53 + 1), (np.int64, -(2**53 + 1))])
def test_nonfinite_or_inexact_input_rejected(dtype, value):
    with pytest.raises(ValueError):
        preprocess_image(np.array([[[0, value]]], dtype=dtype), check_preprocessing_args([settings()]))


def test_height_scales_with_intensity_and_signed_residual_does_not_wrap():
    image = np.array([[[10, 40, 15], [20, 25, 30]]], dtype=np.uint16)
    expected = preprocess_image(image, check_preprocessing_args([settings()]))
    for scale, offset in ((1, -25), (257, 10), (1/255, 0)):
        actual = preprocess_image(image.astype(float)*scale+offset,
                                  check_preprocessing_args([settings(kernel_height=8*scale)]))
        np.testing.assert_allclose(actual, expected*scale, atol=1e-12)
    signed = np.array([[[-32768, 32767]]], dtype=np.int16)
    assert preprocess_image(signed, check_preprocessing_args([settings()]))[0, 0, 1] > 32767
    level = np.array([[[2**53 - 2, 2**53]]], dtype=np.uint64)
    np.testing.assert_array_equal(preprocess_image(level, check_preprocessing_args([settings()])), [[[0, 2]]])
    extreme = np.finfo(float).max
    with pytest.raises(FloatingPointError):
        preprocess_image(np.array([[[-extreme, extreme]]]), check_preprocessing_args([settings()]))


@pytest.mark.parametrize("sequence", [("gaussian", "plane"), ("median", "plane"),
    ("plane", "normalize"), ("normalize", "plane"), ("plane", "plane"),
    ("volume", "plane"), ("plane", "volume", "normalize", "plane")])
def test_exact_sequential_order(sequence):
    rng = np.random.default_rng(42)
    stack = rng.integers(30, 230, (4, 2, 8, 11), dtype=np.uint16)
    selected = [1, 0, 1]
    expected = stack[:, selected]
    options = []
    for i, method in enumerate(sequence):
        if method == "gaussian":
            options.append(dict(method=method, scope="plane", sigma=.8, sigma_units="px"))
            expected = gaussian_filter(expected, (0, 0, .8, .8), output=np.float32)
        elif method == "median":
            options.append(dict(method=method, scope="plane", radius=1, radius_units="px"))
            expected = median_filter(expected, (1, 1, 3, 3))
        elif method == "normalize":
            options.append(dict(method="stardist_normalizer", scope="volume"))
            expected = normalize(expected, axis=(0, 2, 3))
        else:
            h = (.05 if "normalize" in sequence[:i] else 8) * (i+1)
            options.append(settings(scope=method, kernel_height=h))
            if method == "plane":
                k = ellipsoid_kernel((6, 6), h)
                expected = np.array([[reference(channel, k) for channel in plane] for plane in expected])
            else:
                k = ellipsoid_kernel((6, 6, 6), h)
                expected = np.stack([reference(expected[:, c], k) for c in range(len(selected))], axis=1)
    ops = check_preprocessing_args(options)
    np.testing.assert_array_equal(preprocess_image(stack[:, selected], ops), expected)
    np.testing.assert_array_equal(list(preprocess_planes(stack, selected, ops)), expected)


def test_volume_normalization_streams_into_plane_rolling_ball_and_reuses_kernel():
    stack = np.arange(4*2*7*9, dtype=np.uint16).reshape(4, 2, 7, 9)
    ops = check_preprocessing_args([dict(method="stardist_normalizer", scope="volume"), settings(), settings()])
    with patch("qlivecell.celltrack.core.segmentation.rolling_ball._rolling_ball_kernel", wraps=_rolling_ball_kernel) as build:
        with patch("qlivecell.celltrack.core.segmentation.preprocessing.stardist_normalizer") as full_normalization:
            stream = preprocess_planes(stack, [1, 0, 1], ops)
            first = next(stream)
            assert first.shape == (3, 7, 9)
            assert len(list(stream)) == 3
            full_normalization.assert_not_called()
        build.assert_called_once()


@pytest.mark.parametrize("method", ["stardist2D", "stardist3D", "cellpose2D", "cellpose3D"])
@pytest.mark.parametrize("scope", ["plane", "volume"])
def test_rolling_ball_adapter_preserves_native_tracks(tmp_path, method, scope):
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
    radius = .6 if scope == "plane" else (1.5, .6, .6)
    kernel = ellipsoid_kernel((4, 6) if scope == "plane" else (2, 4, 6), 8)
    expected = [np.array([reference(plane, kernel) for plane in movie[:, 2]]) if scope == "plane"
                else reference(movie[:, 2], kernel) for movie in native]
    geometry = np.zeros((8, 11), dtype=np.uint16)
    geometry[2:5, 3:6] = 1
    geometry[3, 4] = 0
    raster = np.stack([geometry]*3) if volume else geometry.copy()
    if not volume:
        raster[0, 0] = 6  # The native zero-signal candidate fails the 2D intensity gate.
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
        assert image.dtype == np.float64 and not np.shares_memory(image, tracker.hyperstack)
        if stardist:
            assert axes == ("ZCYX" if volume else "CYX")
        else:
            assert kwargs["channel_axis"] == (1 if volume else 0)
        calls.append(ref(image))
        image.fill(0)
        return raster, {}

    model = SimpleNamespace(predict_instances=infer) if stardist else SimpleNamespace(eval=infer)
    results = tmp_path / "results"
    batch = {"batch_size": 1, "batch_overlap": 0}
    tracker = cellSegTrack(source, str(results),
                           segmentation_args=dict(method=method, model=model, input_channels=[2, 0, 2]),
                           preprocessing_args=[settings(scope=scope, radius=radius, radius_units="um")],
                           analysis_channel=1, calibration={"voxel_size_um": (1.5, .3, .2)},
                           batch_args=batch, concatenation3D_args={"do_3Dconcatenation": False})
    tracker.cell_segmentation()
    saved = raster if volume else np.stack([(geometry > 0) * (z + 1) for z in range(3)])
    for t in range(2):
        np.testing.assert_array_equal(np.load(results / f"{t}.npy"), saved)
    seen = 2 if volume else 6
    assert len(calls) == seen and all(previous() is None for previous in calls)
    with patch("qlivecell.celltrack.celltrack.get_labels_centers", wraps=get_labels_centers) as measure:
        tracker.cell_tracking()
    for t, call in enumerate(measure.call_args_list):
        np.testing.assert_array_equal(call.args[0], native[t:t + 2, :, 1])
    tracker.load()
    tracker.apoptotic_events.append(List([int(tracker.jitcells[0].label), 0]))
    tracker.store_CT_info()
    save_CT_info(tracker.CT_info, tracker.path_to_save)
    tracked = [np.load(results / f"{t}.npy") for t in range(2)]
    np.testing.assert_array_equal(tracked[0], tracked[1])
    np.testing.assert_array_equal(tracked[0] != 0, saved != 0)

    with patch("qlivecell.celltrack.core.segmentation.preprocessing.rolling_ball") as execute:
        reopened = cellSegTrack(source, str(results), batch_args=batch)
        reopened.load()
        for t in (1, 0):
            reopened.set_batch(batch_number=t, force=True, plotting=False)
            np.testing.assert_array_equal(reopened.hyperstack, native[t:t+1])
            check_caches(reopened.jitcells, native[t:t+1, :, 1], "weighted_centroid")
            np.testing.assert_array_equal(np.load(results / f"{t}.npy"), tracked[t])
        execute.assert_not_called()
    assert [list(event) for event in reopened.apoptotic_events] == [list(tracker.apoptotic_events[0])]
    assert len(calls) == seen and source.read_bytes() == before
