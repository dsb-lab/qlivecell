from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args, preprocess_image, preprocess_planes,
)
from qlivecell.celltrack.core.segmentation.segmentation import (
    cell_segmentation3D, fill_segmentation_args,
)


@pytest.mark.parametrize("method", ["stardist2D", "stardist3D"])
@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
@pytest.mark.parametrize("scopes", [(), ("plane",), ("volume",), ("plane", "volume", "volume", "plane")])
def test_preprocessing_values_and_order(method, dtype, scopes):
    is_3d = method.endswith("3D")
    z, y, x = np.indices((3, 5, 9))
    reference = np.stack((z * 50 + x + y, np.full_like(z, 320), 500 + z * 400 + x * 11 + y), axis=1)
    reference = reference.astype(dtype)
    reference[0, 0] = 0
    reference[1, 0] = 7
    reference[-1, 2, -1, -1] = 10000
    original = reference.copy()
    channels = [2, 0, 2]
    expected = reference[:, channels]
    preprocessing_args = []
    for i, scope in enumerate(scopes):
        clip = i % 2 == 1
        pmin, pmax = (3, 99.8) if i % 2 == 0 else (10, 85)
        preprocessing_args.append(dict(method="stardist_normalizer", scope=scope,
                                       pmin=pmin, pmax=pmax, clip=clip))
        axes = (0, 2, 3) if scope == "volume" else (2, 3)
        low, high = np.quantile(expected, [pmin / 100, pmax / 100], axis=axes,
                                keepdims=True).astype(np.float32)
        expected = (expected.astype(np.float32) - low) / (high - low + np.float32(1e-20))
        if clip:
            expected = np.clip(expected, 0, 1)

    calls = []

    def infer(image, axes=None):
        np.testing.assert_array_equal(image, expected if is_3d else expected[len(calls)])
        assert image.dtype == expected.dtype
        assert not np.shares_memory(image, reference)
        assert axes == ("ZCYX" if is_3d else "CYX")
        image.fill(42)
        calls.append(True)
        return np.zeros((3, 5, 9) if is_3d else (5, 9), dtype=np.uint16), {}

    args, model_args = fill_segmentation_args(
        {"method": method, "model": SimpleNamespace(predict_instances=infer)}
    )
    saved_args = deepcopy(preprocessing_args)
    operations = check_preprocessing_args(preprocessing_args)
    volume = reference[:, channels] if is_3d else reference
    cell_segmentation3D(volume, args, model_args, reference=reference, analysis_channel=1,
                        channel_selection=None if is_3d else channels, preprocessing_args=operations)
    assert calls == ([True] if is_3d else [True] * 3)
    assert preprocessing_args == saved_args
    np.testing.assert_array_equal(reference, original)


@pytest.mark.parametrize("stream_normalization", [False, True])
def test_non_streaming_volume_operation_preserves_order(stream_normalization):
    from csbdeep.utils import normalize

    z, y, x = np.indices((3, 5, 7))
    stack = np.stack((z * 50 + x * y, 400 + z * x + 20 * y), axis=1).astype(np.uint16)
    original = stack.copy()
    channels = [1, 0, 1]
    head, volume, tail = check_preprocessing_args([
        dict(method="stardist_normalizer", scope="plane", pmin=10, pmax=75),
        dict(method="stardist_normalizer", scope="volume"),
        dict(method="stardist_normalizer", scope="plane", pmin=5, pmax=85, clip=True),
    ])
    before_volume = normalize(stack[:, channels], 10, 75, axis=(-2, -1))
    expected = before_volume + before_volume[:1] ** 2
    if stream_normalization:
        expected = normalize(expected, np.float64(3), np.float64(99.8), axis=(0, 2, 3))
    expected = normalize(expected, np.float64(5), np.float64(85), axis=(-2, -1), clip=True)

    volume_step = {"method": "test_volume", "scope": "volume"}
    operations = [head, volume_step]
    if stream_normalization:
        operations.append(volume)
    operations.append(tail)
    calls = []

    def dispatch(image, steps):
        for step in steps:
            if step is volume_step:
                np.testing.assert_array_equal(image, before_volume)
                calls.append(True)
                image = image + image[:1] ** 2
            else:
                image = preprocess_image(image, [step])
        return image

    with patch("qlivecell.celltrack.core.segmentation.preprocessing.preprocess_image", side_effect=dispatch):
        actual = list(preprocess_planes(stack, channels, operations))

    assert calls == [True]
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(stack, original)
    with pytest.raises(ValueError, match="Unsupported preprocessing method"):
        list(preprocess_planes(stack, channels, operations))


def test_streaming_preserves_csbdeep_nonfinite_behaviour():
    from csbdeep.utils import normalize

    stack = np.arange(60, dtype=np.float32).reshape(2, 2, 3, 5)
    stack[0, 0, 1, 1] = np.nan
    stack[1, 1, 2, 4] = np.inf
    with np.errstate(invalid="ignore"):
        for scope in ("plane", "volume"):
            operations = check_preprocessing_args([{"method": "stardist_normalizer", "scope": scope}])
            axes = (0, 2, 3) if scope == "volume" else (-2, -1)
            expected = normalize(stack, axis=axes)
            np.testing.assert_array_equal(preprocess_image(stack, operations), expected)
            np.testing.assert_array_equal(list(preprocess_planes(stack, None, operations)), expected)
    assert np.isnan(expected[:, 0]).all()


@pytest.mark.parametrize("settings,error", [
    ({}, "list"), ([None], "supported method"), ([{"method": "unknown"}], "supported method"),
    ([{"method": "stardist_normalizer"}], "scope"),
    ([{"method": "stardist_normalizer", "scope": "time"}], "scope"),
    ([{"method": "stardist_normalizer", "scope": "plane", "axis": -1}], "Unknown"),
    ([{"method": "stardist_normalizer", "scope": "plane", "pmin": 101}], "pmin"),
    ([{"method": "stardist_normalizer", "scope": "plane", "pmax": float("nan")}], "pmin"),
    ([{"method": "stardist_normalizer", "scope": "plane", "pmin": True}], "pmin"),
    ([{"method": "stardist_normalizer", "scope": "plane", "clip": 1}], "clip"),
])
def test_invalid_preprocessing_configuration_is_rejected(settings, error):
    with pytest.raises(ValueError, match=error):
        check_preprocessing_args(settings)


def test_removed_segmentation_blur_is_rejected_before_results(tmp_path):
    output = tmp_path / "results"
    output.mkdir()
    raster = output / "0.npy"
    np.save(raster, np.full((2, 3, 5), 7, dtype=np.uint16))
    original = raster.read_bytes()
    with pytest.raises(Exception, match="key blur is not a correct argument"):
        cellSegTrack(tmp_path / "unused.tif", str(output),
                     segmentation_args={"method": "stardist2D", "blur": [1, 1],
                                        "model": SimpleNamespace(predict_instances=lambda image: None)})
    assert raster.read_bytes() == original
    assert list(output.iterdir()) == [raster]


def test_stardist_native_normalizer_receives_preprocessed_image():
    image = np.arange(15, dtype=np.uint16).reshape(1, 1, 3, 5) + 600
    expected = (image[0, 0].astype(np.float32) - 600) / 14
    calls = []

    def native_normalizer(prepared):
        np.testing.assert_array_equal(prepared, expected)
        calls.append(True)
        return prepared * 2

    def infer(prepared, normalizer=None, axes=None):
        np.testing.assert_array_equal(normalizer(prepared), expected * 2)
        return np.zeros((3, 5), dtype=np.uint16), {}

    args, model_args = fill_segmentation_args(
        {"method": "stardist2D", "model": SimpleNamespace(predict_instances=infer),
         "normalizer": native_normalizer}
    )
    operations = check_preprocessing_args(
        [{"method": "stardist_normalizer", "scope": "plane", "pmin": 0, "pmax": 100}]
    )
    cell_segmentation3D(image, args, model_args, preprocessing_args=operations)
    assert calls == [True]


@pytest.mark.parametrize("method", ["cellpose2D", "cellpose3D"])
@pytest.mark.parametrize("version", ["3.1.1.2", "4.2.1.1"])
def test_preprocessing_keeps_native_cellpose_normalization(method, version):
    is_3d = method.endswith("3D")
    stack = np.arange(60, dtype=np.uint16).reshape(2, 2, 3, 5)
    expected = np.arange(15, dtype=np.float32).reshape(3, 5) / np.float32(14)
    options = dict(method="stardist_normalizer", scope="plane", pmin=0, pmax=100)
    operations = check_preprocessing_args([options])
    seen = []

    def infer(image, normalize=True, **kwargs):
        np.testing.assert_array_equal(image[..., 0, :, :], np.broadcast_to(expected, image[..., 0, :, :].shape))
        seen.append(normalize)
        return (np.zeros((2, 3, 5) if is_3d else (3, 5), dtype=np.uint16),)

    model = SimpleNamespace(nchan=2, eval=infer)
    for settings in ({}, {"normalize": False}, {"normalize": True},
                     {"normalize": {"percentile": (5, 95), "norm3D": False}}):
        args, model_args = fill_segmentation_args(dict(settings, model=model, method=method))
        with patch("qlivecell.celltrack.core.segmentation.segmentation.version", return_value=version):
            cell_segmentation3D(stack, args, model_args, preprocessing_args=operations)
    assert seen[::1 if is_3d else 2] == [
        {"normalize": True}, {"normalize": False}, {"normalize": True},
        {"normalize": True, "percentile": (5, 95), "norm3D": False},
    ]
