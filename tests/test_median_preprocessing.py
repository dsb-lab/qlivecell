from types import SimpleNamespace
from weakref import ref

import numpy as np
import pytest
import tifffile
from csbdeep.utils import normalize
from scipy.ndimage import gaussian_filter, median_filter

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args, preprocess_image, preprocess_planes,
)
from test_cell_discontinuities import check_caches


@pytest.mark.parametrize("scope,units,radius,size", [
    ("plane", "px", 1, (1, 3, 3)),
    ("volume", "px", 1, (3, 3, 3)),
    ("plane", "um", 0.6, (1, 5, 7)),
    ("volume", "um", (2, 0.6, 0.6), (3, 5, 7)),
    ("volume", "px", (1, 0, 2), (3, 1, 5)),
])
def test_median_preserves_channel_independence(scope, units, radius, size):
    stack = np.zeros((3, 3, 7, 11), dtype=np.uint16)
    stack[::2, 0, 1:6, 1:9] = 2000
    stack[0, 0, 3, 4] = 0
    stack[1, 2, 3, 8] = 55000
    original = stack.copy()
    options = dict(method="median", scope=scope, radius=radius, radius_units=units)
    operations = check_preprocessing_args(
        [options], voxel_size=(1.5, 0.3, 0.2), spatial_shape=(3, 7, 11),
    )
    channels = [2, 1, 0, 2]
    expected = np.stack([median_filter(stack[:, c], size) for c in channels], axis=1)
    actual = preprocess_image(stack[:, channels], operations)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(list(preprocess_planes(stack, channels, operations)), expected)
    assert actual.dtype == np.uint16
    assert not np.any(actual[:, 1])
    assert actual[1, 2, 3, 4] == (2000 if scope == "volume" else 0)
    np.testing.assert_array_equal(stack, original)
    assert options["radius"] == radius


def test_median_floors_physical_radii_at_exact_decimal_boundaries():
    options = dict(method="median", radius=0.6, scope="volume")
    voxel_size = (1.5, 0.3, 0.2)
    assert check_preprocessing_args([options], voxel_size=voxel_size)[0]["radius"] == (0, 2, 3)
    options["radius"] = np.nextafter(0.6, 0)
    assert check_preprocessing_args([options], voxel_size=voxel_size)[0]["radius"] == (0, 1, 2)


def test_median_only_requires_calibration_for_relevant_axes():
    options = dict(method="median", scope="volume", radius=(0, 0.6, 0.6))
    # X is singleton, and a zero Z radius does not require Z calibration.
    operations = check_preprocessing_args([options], voxel_size=(None, 0.3, None), spatial_shape=(3, 7, 1))
    assert operations[0]["radius"] == (0, 2, 0)
    with pytest.raises(ValueError, match="requires Y voxel_size_um"):
        check_preprocessing_args([options], spatial_shape=(3, 7, 1))


@pytest.mark.parametrize("options,voxel_size", [
    (dict(radius=0, radius_units="px"), (None, None, None)),
    (dict(radius=(0, 0, 0)), (None, None, None)),
    (dict(radius=0.1), (1.5, 0.3, 0.2)),
])
def test_median_zero_sample_radius_returns_input(options, voxel_size):
    stack = np.arange(60, dtype=np.uint16).reshape(2, 2, 3, 5)
    ops = check_preprocessing_args([dict(options, method="median", scope="volume")], voxel_size=voxel_size)
    assert ops == []
    assert preprocess_image(stack, ops) is stack
    assert np.shares_memory(next(preprocess_planes(stack, None, ops)), stack)


@pytest.mark.parametrize("dtype,level", [
    (np.bool_, True), (np.uint8, 180), (np.uint16, 2000),
    (np.uint32, 2**31 + 1), (np.uint64, 2**53), (np.int16, -2000),
    (np.int32, -2**30 - 1), (np.int64, -(2**53)),
    (np.float16, 1.25), (np.float32, -3900.25), (np.float64, 7.000000000000001),
])
def test_median_preserves_dtype_and_sample_values(dtype, level):
    plane = np.full((2, 5, 7), level, dtype=dtype)
    original = plane.copy()
    plane[0, 2, 3] = 0
    operations = check_preprocessing_args([dict(method="median", scope="plane", radius=1, radius_units="px")])
    filtered = preprocess_image(plane, operations)
    assert filtered.dtype == dtype
    assert not np.shares_memory(filtered, plane)
    np.testing.assert_array_equal(filtered, original)
    assert plane[0, 2, 3] == 0


@pytest.mark.parametrize("dtype,value", [(np.uint64, 2**53 + 1), (np.int64, -(2**53 + 1))])
def test_median_rejects_64bit_integer_precision_loss(dtype, value):
    plane = np.full((1, 3, 5), value, dtype=dtype)
    operations = check_preprocessing_args([dict(method="median", scope="plane", radius=1, radius_units="px")])
    with pytest.raises(ValueError, match="64-bit integer samples"):
        preprocess_image(plane, operations)


def test_median_retains_infinities_and_rejects_nans():
    plane = np.array([[[np.inf, np.inf, -np.inf, 2, -np.inf]]], dtype=np.float64)
    operations = check_preprocessing_args(
        [dict(method="median", scope="plane", radius=(0, 1), radius_units="px")],
    )
    expected = [[[np.inf, np.inf, 2, -np.inf, -np.inf]]]
    np.testing.assert_array_equal(preprocess_image(plane, operations), expected)
    plane[0, 0, 2] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        preprocess_image(plane, operations)


@pytest.mark.parametrize("mode", ["reflect", "nearest", "mirror", "wrap", "constant"])
def test_median_edges_on_small_images(mode):
    stack = np.array([[[[2000, 2, 1000], [5, 0, 7]]]], dtype=np.uint16)
    options = dict(method="median", scope="volume", radius=(4, 2, 3), radius_units="px", mode=mode)
    if mode == "constant":
        options["cval"] = 137
    operations = check_preprocessing_args([options], spatial_shape=(1, 2, 3))
    expected = median_filter(stack[0, 0], (5, 7), mode=mode, cval=options.get("cval", 0))
    np.testing.assert_array_equal(preprocess_image(stack, operations)[0, 0], expected)
    np.testing.assert_array_equal(list(preprocess_planes(stack, None, operations))[0][0], expected)


@pytest.mark.parametrize("dtype,cval", [
    (np.uint16, 0.25), (np.uint8, 256), (np.int16, -32769),
    (np.uint64, 2**53 + 1), (np.float16, 70000),
])
def test_median_rejects_unrepresentable_padding(dtype, cval):
    plane = np.ones((1, 2, 3), dtype=dtype)
    operations = check_preprocessing_args([
        dict(method="median", scope="plane", radius=1, radius_units="px", mode="constant", cval=cval),
    ])
    with pytest.raises(ValueError, match="median cval"):
        preprocess_image(plane, operations)


@pytest.mark.parametrize("settings,error", [
    ({"radius": None}, "radius"), ({"radius": True}, "radius"), ({"radius": -1}, "nonnegative"),
    ({"radius": np.inf}, "finite"), ({"radius": (0, np.nan)}, "finite"),
    ({"radius": (0, 1.5)}, "whole samples"), ({"radius": [1]}, "YX order"),
    ({"scope": "volume", "radius": [1, 2]}, "ZYX order"),
    ({"scope": "time"}, "scope"), ({"radius_units": "mm"}, "radius_units"),
    ({"mode": "bad"}, "boundary mode"), ({"cval": 5}, "constant"),
    ({"mode": "constant", "cval": np.inf}, "finite"), ({"footprint": "round"}, "Unknown"),
])
def test_invalid_median_configuration(settings, error):
    options = dict(method="median", scope="plane", radius=1, radius_units="px")
    options.update(settings)
    with pytest.raises(ValueError, match=error):
        check_preprocessing_args([options])


def test_median_legacy_isotropization_limits_z():
    options = dict(method="median", scope="volume", radius=0.25)
    voxel_size = (1.5, 0.2, 0.2)
    with pytest.raises(ValueError, match="along Z cannot be combined with make_isotropic"):
        check_preprocessing_args([options], voxel_size=voxel_size, spatial_shape=(3, 7, 7), make_isotropic=True)
    options["radius"] = (0, 0.25, 0.25)
    assert check_preprocessing_args([options], voxel_size=voxel_size, make_isotropic=True)[0]["radius"] == (0, 1, 1)


@pytest.mark.parametrize("sequence", [
    ("plane", "gaussian"), ("gaussian", "plane"),
    ("plane", "normalize"), ("normalize", "plane"),
    ("plane", "volume"), ("volume", "plane"), ("volume", "volume"),
])
def test_median_sequences_match_independent_ordered_operations(sequence):
    stack = np.zeros((3, 2, 7, 11), dtype=np.uint16)
    stack[0, 0, 1:4, 2:6] = 1100
    stack[1, 0, 2:6, 4:8] = 2700
    stack[2, 1, 3:6, 5:8] = 17000
    channels = [1, 0, 1]
    expected = stack[:, channels]
    options = []
    for i, method in enumerate(sequence):
        if method == "normalize":
            options.append(dict(method="stardist_normalizer", scope="volume", pmin=10, pmax=82, clip=True))
            expected = normalize(expected, 10, 82, axis=(0, 2, 3), clip=True)
        elif method == "gaussian":
            options.append(dict(method=method, scope="plane", sigma=1.1, sigma_units="px"))
            expected = np.stack([gaussian_filter(expected[:, c], (0, 1.1, 1.1), output=np.float32)
                                 for c in range(len(channels))], axis=1)
        else:
            radius = (i + 1, 1) if method == "plane" else (1, i + 1, 1)
            options.append(dict(method="median", scope=method, radius=radius, radius_units="px"))
            size = tuple(2 * r + 1 for r in radius)
            if method == "plane":
                size = (1, *size)
            expected = np.stack([median_filter(expected[:, c], size) for c in range(len(channels))], axis=1)
    operations = check_preprocessing_args(options)
    actual = preprocess_image(stack[:, channels], operations)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(list(preprocess_planes(stack, channels, operations)), expected)


@pytest.mark.parametrize("method", ["stardist2D", "stardist3D", "cellpose2D", "cellpose3D"])
@pytest.mark.parametrize("scope", ["plane", "volume"])
def test_median_adapter_preserves_reference_and_saved_geometry(tmp_path, method, scope):
    volume = method.endswith("3D")
    stardist = method.startswith("stardist")
    t, z, y, x = np.indices((2, 3, 8, 11))
    analysis = 100 + x + 5*y + 100*z
    bright = 2000 + (x > 5) * 2000 + 500*t
    bright[0, 1, 2, 3] = 50000
    native = np.stack((np.zeros_like(analysis), analysis, bright), axis=2).astype(np.uint16)
    source = tmp_path / "source.ome.tif"
    tifffile.imwrite(source, native, ome=True, photometric="minisblack", metadata={"axes": "TZCYX"})
    before = source.read_bytes()
    radius = 0.6 if scope == "plane" else (1.5, 0.6, 0.6)
    size = (1 if scope == "plane" else 3, 5, 7)
    expected = [median_filter(movie[:, 2], size) for movie in native]
    geometry = np.zeros((8, 11), dtype=np.uint16)
    geometry[2:5, 3:6] = 5
    geometry[3, 4] = 0
    raster = np.stack([geometry] * 3) if volume else geometry
    calls = []

    def infer(image, axes=None, **kwargs):
        assert all(previous() is None for previous in calls)
        if volume:
            wanted = expected[len(calls)]
        else:
            frame, plane = divmod(len(calls), 3)
            wanted = expected[frame][plane]
        np.testing.assert_array_equal(image[:, 0] if volume else image[0], wanted)
        assert not np.any(image[:, 1] if volume else image[1])
        assert image.dtype == native.dtype and not np.shares_memory(image, tracker.hyperstack)
        if stardist:
            assert axes == ("ZCYX" if volume else "CYX")
        else:
            assert kwargs["channel_axis"] == (1 if volume else 0)
        calls.append(ref(image))
        image.fill(0)
        return raster, {}

    model = SimpleNamespace(predict_instances=infer) if stardist else SimpleNamespace(eval=infer)
    results = tmp_path / "results"
    tracker = cellSegTrack(source, str(results),
                           segmentation_args=dict(method=method, model=model, input_channels=[2, 0]),
                           preprocessing_args=[dict(method="median", scope=scope, radius=radius)],
                           analysis_channel=1, calibration={"voxel_size_um": (1.5, 0.3, 0.2)},
                           batch_args={"batch_size": 1, "batch_overlap": 0},
                           concatenation3D_args={"do_3Dconcatenation": False})
    tracker.cell_segmentation()
    saved = raster if volume else np.stack([(geometry > 0) * (z + 1) for z in range(3)])
    for t in range(2):
        np.testing.assert_array_equal(np.load(results / f"{t}.npy"), saved)
    seen = 2 if volume else 6
    assert len(calls) == seen
    assert all(previous() is None for previous in calls)
    tracker.load()
    tracker.set_batch(batch_number=1, force=True, plotting=False)
    assert len(calls) == seen
    np.testing.assert_array_equal(tracker.hyperstack, native[1:])
    check_caches(tracker.jitcells, native[1:, :, 1], "weighted_centroid")
    assert source.read_bytes() == before
