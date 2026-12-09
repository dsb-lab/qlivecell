from types import SimpleNamespace
from unittest.mock import Mock, patch
from weakref import ref

from csbdeep.utils import normalize
from numba.typed import List
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, median_filter
from skimage.restoration import ellipsoid_kernel, rolling_ball
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.celltrack import get_labels_centers
from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args, preprocess_image, preprocess_planes,
)
from qlivecell.celltrack.core.tools.save_tools import save_CT_info
from test_cell_discontinuities import check_caches


def settings(**overrides):
    return dict(method="gaussian_background", scope="plane", sigma=1.5, sigma_units="px") | overrides


def reference_channel(image, sigma, *, dtype=np.float64, mode="reflect", cval=0, truncate=4, clip=False):
    working = image.astype(dtype) if image.dtype == np.float16 else image
    bg = gaussian_filter(working, sigma, output=dtype, mode=mode, cval=cval, truncate=truncate)
    result = np.subtract(image, bg, dtype=dtype)
    return result.clip(0) if clip else result


@pytest.mark.parametrize("scope,units,sigma,expected_sigma", [
    ("plane", "px", 1.5, (0, 1.5, 1.5)),
    ("plane", "um", (0, .5), (0, 0, 2.5)),
    ("volume", "um", 6, (4, 20, 30)),
    ("volume", "px", (1, 0, 2), (1, 0, 2)),
])
@pytest.mark.parametrize("clip", [False, True])
def test_scope_calibration_channels_and_clipping(scope, units, sigma, expected_sigma, clip):
    z, y, x = np.indices((4, 9, 12))
    varied = -800 + 10*z + 6*y + 2*x + 100*((y > 3) & (x > 5))
    stack = np.stack((varied, np.zeros_like(varied), 200 * varied), axis=1).astype(np.int32)
    original = stack.copy()
    options = settings(scope=scope, sigma=sigma, sigma_units=units, clip=clip)
    ops = check_preprocessing_args([options], voxel_size=(1.5, .3, .2), spatial_shape=(4, 9, 12))
    assert ops[0]["sigma"] == expected_sigma[-len(ops[0]["sigma"]):]
    result = preprocess_image(stack, ops)
    expected = np.stack([reference_channel(stack[:, c], expected_sigma, clip=clip) for c in range(3)], axis=1)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(result[:, 1], 0)
    assert (result.min() < 0) != clip
    assert not np.shares_memory(result, stack)
    np.testing.assert_array_equal(stack, original)


@pytest.mark.parametrize("mode", ["reflect", "nearest", "mirror", "wrap", "constant"])
def test_boundary_modes(mode):
    image = np.full((1, 5, 7), 200, dtype=np.uint8)
    image[0, 0, 0] = 220
    args = settings(mode=mode, truncate=1.2)
    if mode == "constant":
        args["cval"] = 188.5
    dtype = np.float64 if mode == "constant" else np.float32
    expected = reference_channel(image[0], (1.5, 1.5), dtype=dtype,
                                 mode=mode, cval=args.get("cval", 0), truncate=1.2)
    actual = preprocess_image(image, check_preprocessing_args([args]))
    assert actual.dtype == dtype
    np.testing.assert_array_equal(actual[0], expected)


@pytest.mark.parametrize("updates,error", [
    ({"sigma": None}, "sigma"), ({"scope": None}, "scope"),
    ({"sigma": [1, 2, 3]}, "YX order"), ({"sigma": -1}, "positive"),
    ({"truncate": 0}, "truncate"), ({"mode": "invalid"}, "boundary"),
    ({"cval": 4}, "cval"), ({"clip": 1}, "clip"), ({"sigma_units": "nm"}, "sigma_units"),
    ({"sigma_units": "um"}, "voxel_size_um"),
])
def test_invalid_settings(updates, error):
    with pytest.raises(ValueError, match=error):
        check_preprocessing_args([settings(**updates)])


@pytest.mark.parametrize("args,shape", [
    (settings(sigma=(0, 0)), None),
    (settings(sigma=.1), (2, 8, 9)),
    (settings(sigma=.12, sigma_units="um"), (2, 8, 9)),
    (settings(sigma=1.2, truncate=.3), None),
    (settings(sigma=(2, 0)), (3, 1, 8)),
    (settings(scope="volume", sigma=(3, 0, 0)), (1, 8, 9)),
    (settings(sigma=.01, truncate=100), (1, 8, 9)),
])
def test_rejects_identity_kernel(args, shape):
    # The physical case has sigmas (.12, .12) in native YX steps.
    with pytest.raises(ValueError, match="effective Gaussian smoothing"):
        check_preprocessing_args([args], spatial_shape=shape, voxel_size=(1.5, 1., 1.))


def test_shape_before_inference_and_existing_filter_identities():
    ops = check_preprocessing_args([settings(sigma=(2, 0))])
    stack = np.ones((3, 2, 1, 7), dtype=np.uint16)
    with pytest.raises(ValueError, match="effective Gaussian smoothing"):
        next(preprocess_planes(stack, None, ops))
    with pytest.raises(ValueError, match="cannot be combined with make_isotropic"):
        check_preprocessing_args([settings(scope="volume")], make_isotropic=True)
    opts = settings(scope="volume", sigma=(0, 0, .125))
    resolved = check_preprocessing_args([opts], make_isotropic=True)
    stack[0, 0, 0, 3] = 2
    actual = preprocess_image(stack, resolved)
    expected = reference_channel(stack[:, 0], (0, 0, .125))
    np.testing.assert_array_equal(actual[:, 0], expected)
    for method, params in (("gaussian", {"sigma": (0, 0), "sigma_units": "px"}),
                           ("median", {"radius": 0, "radius_units": "px"})):
        assert check_preprocessing_args([dict(method=method, scope="plane", **params)]) == []


@pytest.mark.parametrize("dtype,expected_dtype", [
    (np.bool_, np.float32), (np.uint8, np.float32), (np.int8, np.float32),
    (np.float16, np.float32), (np.uint16, np.float64), (np.int16, np.float64),
    (np.uint32, np.float64), (np.int32, np.float64), (np.int64, np.float64),
    (np.uint64, np.float64), (np.float32, np.float64), (np.float64, np.float64),
])
def test_dtype_and_owned_output_reuse(dtype, expected_dtype):
    image = np.array([[[0, 7, 0], [1, 0, 2]]], dtype=dtype)
    ops = check_preprocessing_args([settings(clip=True)])
    from qlivecell.celltrack.core.segmentation.gaussian import gaussian
    with patch("qlivecell.celltrack.core.segmentation.gaussian_background.gaussian", wraps=gaussian) as filtering:
        # Track the resulting array by intercepting the independent Gaussian allocation.
        owned = []
        def capture(*args, **kwargs):
            value = gaussian(*args, **kwargs)
            owned.append(value)
            return value
        filtering.side_effect = capture
        actual = preprocess_image(image, ops)
    assert actual is owned[0] and not np.shares_memory(actual, image)
    assert actual.dtype == expected_dtype
    np.testing.assert_array_equal(actual[0], reference_channel(image[0], (1.5, 1.5), dtype=expected_dtype, clip=True))


@pytest.mark.parametrize("value,dtype", [(np.nan, np.float32), (np.inf, np.float64), (-np.inf, np.float16),
                                        (2**53 + 1, np.uint64), (-(2**53 + 1), np.int64)])
def test_rejects_nonfinite_and_inexact_integer_input(value, dtype):
    with pytest.raises(ValueError):
        preprocess_image(np.array([[[1, value]]], dtype=dtype), check_preprocessing_args([settings()]))


def test_avoids_float32_cancellation_and_rejects_overflow():
    image = np.full((1, 17, 18), 1e8, dtype=np.float32)
    image[0, 7:12, 9:14] += 8
    ops = check_preprocessing_args([settings()])
    result = preprocess_image(image, ops)
    centred = image.astype(float) - 1e8
    np.testing.assert_allclose(result[0], reference_channel(centred[0], (1.5, 1.5)), atol=5e-8)
    assert result.min() < -1
    huge = np.full((1, 11, 11), np.finfo(float).max)
    with pytest.raises(FloatingPointError):
        preprocess_image(huge, check_preprocessing_args([settings(sigma=1)]))


@pytest.mark.parametrize("sequence", [("gaussian", "plane"), ("median", "plane"),
    ("plane", "normalize"), ("normalize", "plane"), ("plane", "rolling"),
    ("plane", "plane"), ("volume", "normalize", "plane"), ("plane", "normalize", "volume")])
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
        elif method == "rolling":
            options.append(dict(method="rolling_ball", scope="plane", radius=2, radius_units="px", kernel_height=8))
            kernel = ellipsoid_kernel((4, 4), 8)
            expected = np.array([[channel - rolling_ball(channel, kernel=kernel) for channel in plane] for plane in expected])
        else:
            opts = settings(scope=method, sigma=1+i*.25, clip=(i % 2 == 0 and sequence != ("plane", "rolling")))
            options.append(opts)
            s = opts["sigma"]
            sigmas = (0 if method == "plane" else s, s, s)
            expected = np.stack([reference_channel(expected[:, c], sigmas, clip=opts["clip"])
                                 for c in range(len(channels))], axis=1)
    ops = check_preprocessing_args(options)
    np.testing.assert_array_equal(preprocess_image(stack[:, channels], ops), expected)
    np.testing.assert_array_equal(list(preprocess_planes(stack, channels, ops)), expected)


def test_volume_normalization_remains_streamed_before_plane_background():
    stack = np.arange(4*2*7*9, dtype=np.uint16).reshape(4, 2, 7, 9)
    ops = check_preprocessing_args([dict(method="stardist_normalizer", scope="volume"), settings()])
    with patch("qlivecell.celltrack.core.segmentation.preprocessing.stardist_normalizer") as full_normalization:
        planes = list(preprocess_planes(stack, [1, 0, 1], ops))
        full_normalization.assert_not_called()
    np.testing.assert_array_equal(planes, preprocess_image(stack[:, [1, 0, 1]], ops))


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
        with pytest.raises(ValueError, match="effective Gaussian smoothing"):
            cellSegTrack(source, str(outdir), segmentation_args=segmentation,
                         preprocessing_args=[settings(scope="volume", sigma=(3, .1, 0))])
    predict.assert_not_called()
    assert not (tmp_path / "new-results").exists()
    assert before == {path.relative_to(results): path.read_bytes() for path in results.rglob("*") if path.is_file()}
    assert source.read_bytes() == source_bytes


@pytest.mark.parametrize("method", ["stardist2D", "stardist3D", "cellpose2D", "cellpose3D"])
@pytest.mark.parametrize("scope", ["plane", "volume"])
def test_gaussian_background_adapter_preserves_native_tracks(tmp_path, method, scope):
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
    sigma = .6 if scope == "plane" else (1.5, .6, .6)
    calibrated = (0 if scope == "plane" else 1, .6/.3, .6/.2)
    expected = [reference_channel(movie[:, 2], calibrated) for movie in native]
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
        assert image.min() < 0
        calls.append(ref(image))
        image.fill(0)
        return raster, {}

    model = SimpleNamespace(predict_instances=infer) if stardist else SimpleNamespace(eval=infer)
    results = tmp_path / "results"
    batch = {"batch_size": 1, "batch_overlap": 0}
    tracker = cellSegTrack(source, str(results),
                           segmentation_args=dict(method=method, model=model, input_channels=[2, 0, 2]),
                           preprocessing_args=[settings(scope=scope, sigma=sigma, sigma_units="um")],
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

    with patch("qlivecell.celltrack.core.segmentation.preprocessing.gaussian_background") as execute:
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
