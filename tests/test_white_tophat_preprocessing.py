from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import Mock, patch
from weakref import ref

import numpy as np
import pytest
import tifffile
from csbdeep.utils import normalize
from numba.typed import List
from scipy.ndimage import gaussian_filter, grey_dilation, grey_erosion, grey_opening, median_filter
from skimage.morphology import disk, ball
from skimage.restoration import ellipsoid_kernel, rolling_ball

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args,
    preprocess_image,
    preprocess_planes,
)
from qlivecell.celltrack.core.segmentation.white_tophat import _white_tophat_footprint
from qlivecell.celltrack.celltrack import get_labels_centers
from qlivecell.celltrack.core.tools.save_tools import save_CT_info
from test_cell_discontinuities import check_caches


def settings(**overrides):
    return dict({"method": "white_tophat", "scope": "plane", "radius": 2, "radius_units": "px"}, **overrides)


def test_calibrated_ellipsoid_and_exact_boundary():
    ops = check_preprocessing_args([settings(scope="volume", radius=6., radius_units="um")],
                                   voxel_size=(1.5, .3, .2))
    assert ops[0]["radius"] == (4, 20, 30)
    footprint = _white_tophat_footprint(ops[0]["radius"], (10, 50, 70))
    z, y, x = np.ogrid[-4:5, -20:21, -30:31]
    expected = (15*z)**2 + (3*y)**2 + (2*x)**2 <= 60**2
    np.testing.assert_array_equal(footprint, expected)
    for radius, inside in ((5., True), (np.nextafter(5., 0), False)):
        ops = check_preprocessing_args([settings(radius=radius)])
        footprint = _white_tophat_footprint(ops[0]["radius"], (13, 15))
        centre = footprint.shape[0]//2
        assert footprint[centre+3, centre+4] == inside


def test_fractional_radii_with_singleton_and_partial_calibration():
    options = settings(scope="volume", radius=(3, .59, 0), radius_units="um")
    ops = check_preprocessing_args([options], spatial_shape=(1, 6, 9), voxel_size=(None, .3, None))
    assert ops[0]["radius"] == (0, Fraction(59, 30), 0)
    image = np.arange(54, dtype=np.uint16).reshape(1, 1, 6, 9)
    image[0, 0, 2, 4] = 100
    expected = image[0, 0] - grey_opening(image[0, 0], size=(3, 1))
    np.testing.assert_array_equal(preprocess_image(image, ops)[0, 0], expected)
    with pytest.raises(ValueError, match="requires Y voxel_size"):
        check_preprocessing_args([options], spatial_shape=(1, 6, 9))


@pytest.mark.parametrize("options,match", [
    ({"radius": None}, "scalar"), ({"radius": -1}, "nonnegative"), ({"radius": (1, 2, 3)}, "YX"),
    ({"radius": False}, "scalar"), ({"radius": np.inf}, "finite"), ({"scope": None}, "scope"),
    ({"radius_units": "nm"}, "radius_units"), ({"mode": "bad"}, "boundary"),
    ({"cval": 5}, "constant"), ({"mode": "constant", "cval": np.inf}, "finite"),
    ({"clip": True}, "Unknown"), ({"radius": (.9, .8)}, "neighbour"),
])
def test_bad_settings(options, match):
    with pytest.raises(ValueError, match=match):
        check_preprocessing_args([settings(**options)])


def test_centre_only_and_legacy_z():
    options = settings(scope="volume", radius=(2, .5, 0))
    with pytest.raises(ValueError, match="neighbour"):
        check_preprocessing_args([options], spatial_shape=(1, 8, 11))
    ops = check_preprocessing_args([options])
    with pytest.raises(ValueError, match="neighbour"):
        preprocess_image(np.zeros((1, 1, 8, 11)), ops)
    with pytest.raises(ValueError, match="along Z"):
        check_preprocessing_args([options], make_isotropic=True)
    ops = check_preprocessing_args([settings(scope="volume", radius=(.5, 1, 0))], make_isotropic=True)
    assert _white_tophat_footprint(ops[0]["radius"], (2, 8, 11)).shape == (1, 3, 1)


@pytest.mark.parametrize("mode", ["reflect", "nearest", "mirror", "wrap", "constant"])
def test_modes_and_large_footprint(mode):
    image = np.array([[96, 158, -93, 5, -97], [-112, 145, -114, -142, -108],
                      [-6, 74, -211, -153, 39]], dtype=np.int16)
    options = dict(mode=mode, cval=200) if mode == "constant" else dict(mode=mode)
    pad_mode = dict(reflect="symmetric", nearest="edge", mirror="reflect", wrap="wrap", constant="constant")[mode]
    for radius in (1, 12):
        footprint = disk(radius)
        pad_args = dict(constant_values=200) if mode == "constant" else {}
        padded = np.pad(image, radius, mode=pad_mode, **pad_args)
        eroded = grey_erosion(padded, footprint=footprint, mode="nearest")[radius:-radius, radius:-radius]
        padded = np.pad(eroded, radius, mode=pad_mode, **pad_args)
        background = grey_dilation(padded, footprint=footprint, mode="nearest")[radius:-radius, radius:-radius]
        actual = preprocess_image(image[None], check_preprocessing_args([settings(radius=radius, **options)]))[0]
        np.testing.assert_array_equal(actual, image.astype(np.int32) - background)
        assert np.any(actual < 0) == (mode == "constant")


@pytest.mark.parametrize("dtype,out", [
    (np.bool_, np.uint8), (np.uint8, np.uint8), (np.uint16, np.uint16),
    (np.uint32, np.uint32), (np.uint64, np.uint64), (np.int8, np.int16),
    (np.int16, np.int32), (np.int32, np.int64), (np.int64, np.int64),
    (np.float16, np.float32), (np.float32, np.float32), (np.float64, np.float64),
])
def test_dtype_residual_and_independence(dtype, out):
    if np.dtype(dtype).kind == "i":
        low, high = (-(2**53), 2**53-1) if dtype == np.int64 else (np.iinfo(dtype).min, np.iinfo(dtype).max)
    else:
        low, high = (2**53-1, 2**53) if dtype == np.uint64 else (0, 1)
    image = np.full((1, 5, 7), low, dtype=dtype)
    image[0, 2, 3] = high
    before = image.copy()
    actual = preprocess_image(image, check_preprocessing_args([settings()]))
    expected = np.zeros_like(image, dtype=out)
    expected[0, 2, 3] = high - low
    assert actual.dtype == out and not np.shares_memory(image, actual)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(image, before)


@pytest.mark.parametrize("dtype,out", [(np.uint8, np.int16), (np.uint16, np.int32), (np.uint64, np.int64)])
def test_constant_padding_retains_negative_residual(dtype, out):
    image = np.full((1, 5, 7), 5, dtype=dtype)
    ops = check_preprocessing_args([settings(mode="constant", cval=10)])
    actual = preprocess_image(image, ops)
    assert actual.dtype == out and actual[0, 0, 0] == -5 and actual[0, 2, 3] == 0


@pytest.mark.parametrize("dtype,value", [(np.float32, np.nan), (np.float64, np.inf),
    (np.float16, -np.inf), (np.int64, -2**53-1), (np.uint64, 2**53+1)])
def test_rejects_nonfinite_or_inexact_input(dtype, value):
    with pytest.raises(ValueError, match="finite|integers"):
        preprocess_image(np.array([[[0, value]]], dtype=dtype), check_preprocessing_args([settings()]))


def test_invalid_type_padding_and_overflow():
    ops = check_preprocessing_args([settings()])
    with pytest.raises(TypeError, match="dtype"):
        preprocess_image(np.ones((1, 3, 5), dtype=np.clongdouble), ops)
    for cval in (-1, 256, .5):
        with pytest.raises(ValueError, match="cval"):
            preprocess_image(np.ones((1, 3, 5), np.uint8),
                             check_preprocessing_args([settings(mode="constant", cval=cval)]))
    image = np.full((1, 3, 5), -np.finfo(np.float32).max, dtype=np.float32)
    image[0, 1, 2] *= -1
    with pytest.raises(FloatingPointError):
        preprocess_image(image, ops)


@pytest.mark.parametrize("sequence", [("gaussian", "plane"), ("median", "plane"),
    ("plane", "normalize"), ("normalize", "plane"), ("plane", "background"),
    ("rolling", "plane"), ("plane", "plane"), ("plane", "volume"), ("volume", "plane")])
def test_ordered_preprocessing_sequence(sequence):
    rng = np.random.default_rng(42)
    stack = rng.integers(30, 230, (4, 2, 8, 11), dtype=np.uint16)
    channels = [1, 0, 1]
    expected = stack[:, channels]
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
        elif method == "background":
            options.append(dict(method="gaussian_background", scope="plane", sigma=.8, sigma_units="px"))
            expected = expected - gaussian_filter(expected, (0, 0, .8, .8), output=np.float64)
        elif method == "rolling":
            options.append(dict(method="rolling_ball", scope="plane", radius=2, radius_units="px", kernel_height=8))
            kernel = ellipsoid_kernel((4, 4), 8)
            expected = np.array([[channel - rolling_ball(channel.astype(float), kernel=kernel)
                                  for channel in plane] for plane in expected])
        else:
            radius = 1 + i
            options.append(settings(scope=method, radius=radius))
            footprint = disk(radius)[None] if method == "plane" else ball(radius)
            expected = np.stack([expected[:, c] - grey_opening(expected[:, c], footprint=footprint)
                                 for c in range(len(channels))], axis=1)
    ops = check_preprocessing_args(options)
    np.testing.assert_array_equal(preprocess_image(stack[:, channels], ops), expected)
    np.testing.assert_array_equal(list(preprocess_planes(stack, channels, ops)), expected)


def test_streamed_normalization_and_footprint_reuse():
    stack = np.arange(4*2*7*9, dtype=np.uint16).reshape(4, 2, 7, 9)
    ops = check_preprocessing_args([dict(method="stardist_normalizer", scope="volume"), settings()])
    with patch("qlivecell.celltrack.core.segmentation.preprocessing.stardist_normalizer") as normalize_full:
        with patch("qlivecell.celltrack.core.segmentation.white_tophat._white_tophat_footprint",
                   wraps=_white_tophat_footprint) as build:
            planes = list(preprocess_planes(stack, [1, 0, 1], ops))
            build.assert_called_once()
        normalize_full.assert_not_called()
    np.testing.assert_array_equal(planes, preprocess_image(stack[:, [1, 0, 1]], ops))


def test_bright_thin_and_broad_structures():
    signal = np.full((25, 32), 100, np.uint16)
    signal[12, 4:13] += 350
    signal[4:11, 20:29] += 500
    signal[20, 20] += 800
    signal[20, 5] -= 50
    result = preprocess_image(signal[None], check_preprocessing_args([settings()]))[0]
    np.testing.assert_array_equal(result[12, 4:13], 350)
    assert result[7, 23] == 0 and result[20, 20] == 800 and result[20, 5] == 0
    assert np.count_nonzero(result[3:12, 19:30]) > 0  # Square corners do not admit the disk.
    assert result[15, 5] == 0


def test_invalid_kernel_before_inference_and_saved_result_modification(tmp_path):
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
    tracker.cell_segmentation()
    predict.reset_mock()
    before = {path.relative_to(results): path.read_bytes() for path in results.rglob("*") if path.is_file()}
    assert (results / "0.npy").is_file() and (results / "info.json").is_file()
    for outdir in (results, tmp_path / "new-results"):
        with pytest.raises(ValueError, match="neighbouring spatial samples"):
            cellSegTrack(source, str(outdir), segmentation_args=segmentation,
                         preprocessing_args=[settings(scope="volume", radius=(3, .1, 0))])
    predict.assert_not_called()
    assert not (tmp_path / "new-results").exists()
    assert before == {path.relative_to(results): path.read_bytes() for path in results.rglob("*") if path.is_file()}
    assert source.read_bytes() == source_bytes


@pytest.mark.parametrize("method", ["stardist2D", "stardist3D", "cellpose2D", "cellpose3D"])
@pytest.mark.parametrize("scope", ["plane", "volume"])
def test_white_tophat_adapter_preserves_native_tracks(tmp_path, method, scope):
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
    z, y, x = np.ogrid[-1:2, -2:3, -3:4]
    footprint = 36*z**2 + 9*y**2 + 4*x**2 <= 36
    if scope == "plane":
        footprint = footprint[1:2]
    expected = [movie[:, 2] - grey_opening(movie[:, 2], footprint=footprint) for movie in native]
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
        assert image.dtype == np.uint16 and not np.shares_memory(image, tracker.hyperstack)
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

    with patch("qlivecell.celltrack.core.segmentation.preprocessing.white_tophat") as execute:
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
