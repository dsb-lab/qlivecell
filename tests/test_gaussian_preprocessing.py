import numpy as np
import pytest
from csbdeep.utils import normalize
from scipy.ndimage import gaussian_filter

from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args, preprocess_image, preprocess_planes,
)


@pytest.mark.parametrize("scope,sigma,units,expected_sigma", [
    ("plane", 0.6, "um", (0, 2, 3)),
    ("volume", 0.6, "um", (0.4, 2, 3)),
    ("plane", (1.25, 0), "px", (0, 1.25, 0)),
    ("volume", (0.8, 0, 2), "px", (0.8, 0, 2)),
])
def test_gaussian_spatial_axes_and_channel_independence(scope, sigma, units, expected_sigma):
    stack = np.zeros((3, 3, 7, 11), dtype=np.uint16)
    stack[0, 0, 3, 4] = 2000
    stack[2, 2, 0, :3] = 35000
    original = stack.copy()
    options = dict(method="gaussian", scope=scope, sigma=sigma, sigma_units=units)
    operations = check_preprocessing_args([options], voxel_size=(1.5, 0.3, 0.2), spatial_shape=(3, 7, 11))
    expected = np.stack([gaussian_filter(stack[:, c], expected_sigma, output=np.float32)
                         for c in (2, 1, 0, 2)], axis=1)

    actual = preprocess_image(stack[:, [2, 1, 0, 2]], operations)
    streamed = list(preprocess_planes(stack, [2, 1, 0, 2], operations))
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(streamed, expected)
    assert actual.dtype == np.float32
    assert not np.any(actual[:, 1])
    assert bool(np.any(actual[1, 2])) == (scope == "volume")
    np.testing.assert_array_equal(stack, original)
    assert options["sigma"] == sigma


@pytest.mark.parametrize("dtype,out_dtype,level", [
    (np.uint8, np.float32, 180), (np.uint16, np.float32, 2000),
    (np.int16, np.float32, -2000), (np.uint32, np.float64, 2**27 + 5),
    (np.int64, np.float64, -(2**49 + 3)), (np.uint64, np.float64, 2**49 + 3),
    (np.float16, np.float32, 11.5), (np.float32, np.float32, 2000),
    (np.float64, np.float64, 2000.000000001),
])
def test_gaussian_dtype_and_intensity_scale(dtype, out_dtype, level):
    plane = np.full((2, 5, 7), level, dtype=dtype)
    options = dict(method="gaussian", scope="plane", sigma=1.5, sigma_units="px")
    operations = check_preprocessing_args([options])
    filtered = preprocess_image(plane, operations)
    assert filtered.dtype == out_dtype
    np.testing.assert_allclose(filtered, level, rtol=2e-15, atol=0)

    plane[0, 0, 3] = 0
    original = plane.copy()
    source = plane.astype(np.float32) if dtype == np.float16 else plane
    expected = np.stack([gaussian_filter(channel, 1.5, output=out_dtype) for channel in source])
    np.testing.assert_array_equal(preprocess_image(plane, operations), expected)
    np.testing.assert_array_equal(plane, original)


@pytest.mark.parametrize("mode", ["reflect", "nearest", "mirror", "wrap", "constant"])
def test_gaussian_boundary_modes_on_small_planes(mode):
    plane = np.array([[[1000, 0, 0], [0, 0, 700]]], dtype=np.uint16)
    options = dict(method="gaussian", scope="plane", sigma=(2., 3.), sigma_units="px",
                   mode=mode, truncate=2.5)
    if mode == "constant":
        options["cval"] = 137
    expected = gaussian_filter(plane[0], (2., 3.), output=np.float32, mode=mode,
                               truncate=2.5, cval=options.get("cval", 0))
    np.testing.assert_array_equal(preprocess_image(plane, check_preprocessing_args([options]))[0],
                                  expected)


@pytest.mark.parametrize("settings,error", [
    ({"sigma": None}, "sigma"), ({"sigma": True}, "sigma"), ({"sigma": 0}, "positive"),
    ({"sigma": -1}, "positive"), ({"sigma": np.inf}, "finite"),
    ({"sigma": (1, np.nan)}, "finite"), ({"sigma": (1, -2)}, "nonnegative"),
    ({"sigma": [1]}, "YX order"), ({"scope": "volume", "sigma": [1, 2]}, "ZYX order"),
    ({"scope": "time"}, "scope"), ({"sigma_units": "mm"}, "sigma_units"),
    ({"truncate": 0}, "truncate"), ({"truncate": np.inf}, "truncate"),
    ({"mode": "bad"}, "boundary mode"), ({"cval": 5}, "constant"),
    ({"mode": "constant", "cval": np.inf}, "finite"), ({"axis": 1}, "Unknown"),
])
def test_invalid_gaussian_configuration(settings, error):
    options = dict(method="gaussian", scope="plane", sigma=1, sigma_units="px")
    options.update(settings)
    with pytest.raises(ValueError, match=error):
        check_preprocessing_args([options])


def test_gaussian_requires_calibration_only_on_filtered_axes():
    options = dict(method="gaussian", scope="volume", sigma=(0, 0.4, 0))
    operations = check_preprocessing_args([options], voxel_size=(None, 0.2, None),
                                          spatial_shape=(3, 5, 7))
    assert operations[0]["sigma"] == (0, 2, 0)
    with pytest.raises(ValueError, match="requires Y voxel_size_um"):
        check_preprocessing_args([options], spatial_shape=(3, 5, 7))

    # Z and X are singleton dimensions, even with constant padding.
    options = dict(method="gaussian", scope="volume", sigma=0.4, mode="constant", cval=10)
    stack = np.arange(7, dtype=np.uint16).reshape(1, 1, 7, 1)
    operations = check_preprocessing_args([options], voxel_size=(None, 0.2, None), spatial_shape=(1, 7, 1))
    expected = gaussian_filter(stack[0, 0, :, 0], 2, mode="constant", cval=10, output=np.float32)
    np.testing.assert_array_equal(preprocess_image(stack, operations)[0, 0, :, 0], expected)


def test_gaussian_zero_sigma_returns_the_original_array():
    stack = np.arange(60, dtype=np.uint16).reshape(2, 2, 3, 5)
    ops = check_preprocessing_args([dict(method="gaussian", scope="volume", sigma=(0, 0, 0))])
    assert ops == []
    assert preprocess_image(stack, ops) is stack
    assert np.shares_memory(next(preprocess_planes(stack, None, ops)), stack)


@pytest.mark.parametrize("units", ["um", "px"])
def test_gaussian_z_filtering_rejects_legacy_isotropization(units):
    options = dict(method="gaussian", scope="volume", sigma=0.5, sigma_units=units)
    with pytest.raises(ValueError, match="along Z cannot be combined with make_isotropic"):
        check_preprocessing_args([options], voxel_size=(1.5, 0.5, 0.5),
                                 spatial_shape=(2, 7, 1), make_isotropic=True)


@pytest.mark.parametrize("sequence", [
    ("plane", "normalize"), ("normalize", "plane"),
    ("volume", "normalize"), ("normalize", "volume"),
    ("plane", "volume"), ("volume", "plane"), ("volume", "volume"),
    ("plane", "normalize", "volume", "plane"),
])
def test_gaussian_and_normalization_follow_configured_order(sequence):
    stack = np.zeros((3, 2, 7, 11), dtype=np.uint16)
    stack[0, 0, 1, 2] = 2000
    stack[2, 1, 3:6, 5:8] = 17000
    expected = stack[:, [1, 0, 1]]
    options = []
    for i, method in enumerate(sequence):
        if method == "normalize":
            options.append(dict(method="stardist_normalizer", scope="volume", pmin=10, pmax=82, clip=True))
            expected = normalize(expected, 10, 82, axis=(0, 2, 3), clip=True)
        else:
            sigma = 0.8 + i * 0.4
            options.append(dict(method="gaussian", scope=method, sigma=sigma, sigma_units="px"))
            spatial = (0, sigma, sigma) if method == "plane" else (sigma, sigma, sigma)
            expected = np.stack([gaussian_filter(expected[:, c], spatial, output=np.float32)
                                 for c in range(expected.shape[1])], axis=1)
    operations = check_preprocessing_args(options)
    np.testing.assert_array_equal(preprocess_image(stack[:, [1, 0, 1]], operations), expected)
    np.testing.assert_array_equal(list(preprocess_planes(stack, [1, 0, 1], operations)), expected)
