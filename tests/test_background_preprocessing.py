from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args, preprocess_image, preprocess_planes,
)


def test_weighted_affine_calibration_uses_native_targets_and_keeps_inputs(tmp_path):
    image = np.array([[[5, 6, 8]], [[21, 22, 23]], [[20, 40, 60]]], dtype=np.uint16)
    background = np.array([[[5, 10, 15]], [[7, 7, 7]]], dtype=np.uint16)
    weight = np.array([[0, .5, 1]])
    file = tmp_path / "dark.npy"
    np.save(file, background)
    original, old_weight = image.copy(), weight.copy()
    channels = [0, 2, 1, 2]
    settings = dict(method="background_subtraction", scope="plane", target_channels=[2, 0],
                    background=file, background_axes="CYX", weight=weight, weight_axes="YX",
                    scale=[2, 1], offset=[4, 3])
    resolved = check_preprocessing_args([settings], input_channels=channels, channel_count=3)
    expected = [[[5, 1, -2]], [[20, 28, 26]], [[21, 22, 23]], [[20, 28, 26]]]
    result = preprocess_image(image[channels], resolved)
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(image, original)
    np.testing.assert_array_equal(weight, old_weight)
    np.testing.assert_array_equal(np.load(file), background)
    assert not np.shares_memory(result, image)


@pytest.mark.parametrize("scope", ["plane", "volume"])
def test_background_uses_dense_time_and_native_z_before_streamed_normalization(scope):
    z, y, x = np.indices((3, 5, 7))
    image = (100 + 11*z + y + 3*x)[:, None].astype(np.uint16)
    correction = np.stack((z + 2*x, 120 + 8*z + x)).astype(np.uint16)
    weight = (x > 1) & (y > 2)
    settings = dict(method="background_subtraction", scope=scope, target_channels=[0],
                    background=correction, background_axes="TZYX", weight=weight,
                    weight_axes="ZYX", clip=True)
    ops = check_preprocessing_args([settings, dict(method="minmax_normalizer", scope="volume")],
                                   spatial_shape=(3, 5, 7), total_times=2)
    expected = np.maximum(0, image[:, 0].astype(float) - correction[1] * weight)
    expected = ((expected - expected.min()) / (expected.max() - expected.min()))[:, None]
    np.testing.assert_allclose(preprocess_image(image, ops, time_index=1), expected)
    np.testing.assert_allclose(np.stack(list(preprocess_planes(image, None, ops, time_index=1))), expected)
    np.testing.assert_array_equal(correction[1], 120 + 8*z + x)


def test_static_yx_background_shares_z_and_repeated_operations_stay_ordered():
    image = np.arange(60, dtype=np.uint8).reshape(2, 2, 3, 5)
    background = np.ones((3, 5), dtype=np.uint16) * 4
    settings = dict(method="background_subtraction", scope="plane", target_channels=[1],
                    background=background, background_axes="YX")
    ops = check_preprocessing_args([settings, dict(settings, scale=2)], spatial_shape=(2, 3, 5))
    expected = image.astype(float)
    expected[:, 1] -= 12
    np.testing.assert_array_equal(preprocess_image(image, ops), expected)
    np.testing.assert_array_equal(np.stack(list(preprocess_planes(image, None, ops))), expected)
    np.testing.assert_array_equal(background, 4)


@pytest.mark.parametrize("change,message", [
    ({"background_axes": "ZYX"}, "explicit axes"),
    ({"target_channels": [0, 0]}, "distinct"),
    ({"target_channels": [2]}, "input_channels"),
    ({"weight": np.array([[1.1, 0]]), "weight_axes": "YX"}, "in \\[0, 1"),
    ({"background": np.array([[1, 2**53 + 1]], dtype=np.uint64)}, "integer counts"),
    ({"background": np.array([[1., np.nan]])}, "finite"),
    ({"background": np.ones((2, 1, 2)), "background_axes": "TYX"}, "source observation"),
    ({"scale": [1., 2.]}, "one value per target"),
])
def test_background_rejects_bad_calibration(change, message):
    settings = dict(method="background_subtraction", scope="plane", target_channels=[0],
                    background=np.array([[1, 2]]), background_axes="YX")
    with pytest.raises(ValueError, match=message):
        check_preprocessing_args([dict(settings, **change)], spatial_shape=(1, 1, 2),
                                 total_times=3, input_channels=[0, 1], channel_count=3)


def test_background_rejects_missing_time_overflow_and_remapped_channels():
    settings = dict(method="background_subtraction", scope="plane", target_channels=[0],
                    background=np.full((2, 3, 5), 1e308), background_axes="TYX", scale=2.0)
    operations = check_preprocessing_args([settings], total_times=2)
    image = np.ones((1, 3, 5))
    with pytest.raises(ValueError, match="time_index"):
        preprocess_image(image, operations)
    with pytest.raises(FloatingPointError):
        preprocess_image(image, operations, time_index=1)
    with pytest.raises(ValueError, match="before channel transforms"):
        check_preprocessing_args([dict(method="channel_combination", scope="plane", weights=[1, 1]), settings])


@pytest.mark.parametrize("method", ["cellpose2D", "cellpose3D"])
def test_segmentation_keeps_native_pixels_and_maps_time_dependent_background(tmp_path, method):
    source = tmp_path / "source"
    source.mkdir()
    z, y, x = np.indices((2, 7, 9))
    dark = np.stack([21 + t + z + y*x for t in range(3)])
    signal = 51 + 4*z + x
    for t, frame in enumerate(dark):
        image = np.stack((np.full_like(frame, 80), signal + frame), axis=1).astype(np.uint16)
        tifffile.imwrite(source / f"t{t+4:03d}.ome.tif", image, ome=True, photometric="minisblack",
                         metadata={"axes": "ZCYX"})
    received = []

    def infer(image, **kwargs):
        received.append(image.copy())
        shape = (2, 7, 9) if method == "cellpose3D" else (7, 9)
        return (np.ones(shape, dtype=np.uint16),)

    opts = dict(method="background_subtraction", scope="plane", target_channels=[1],
                background=dark, background_axes="TZYX")
    tracker = cellSegTrack(
        source, str(tmp_path / "results"), preprocessing_args=[opts], analysis_channel=0,
        segmentation_args=dict(method=method, model=SimpleNamespace(eval=infer), input_channels=[1]),
        batch_args=dict(name_format="t{:03d}", batch_size=2, batch_overlap=1),
        concatenation3D_args=dict(do_3Dconcatenation=False),
    )
    tracker.cell_segmentation()
    assert tracker.source_indices == [4, 5, 6]
    for index, image in enumerate(received):
        expected = signal if method == "cellpose3D" else signal[index % len(signal)]
        np.testing.assert_array_equal(np.squeeze(image), expected)
    np.testing.assert_array_equal(tracker.hyperstack[0, :, 1], signal + dark[-1])


def test_paired_frame_recovers_calibrated_fluorescence_and_exposes_contamination():
    z, y, x = np.indices((2, 5, 9))
    clean = 7 + 4*(x == 4) + 10*(y == 0)
    shared = 10 + z + y*x
    options = dict(method="background_subtraction", scope="plane", target_channels=[0, 1],
                   source_channels=[2], reference="frame", scale=[2, .5], offset=[5, -3])
    operations = check_preprocessing_args([options], input_channels=[1, 0, 1], channel_count=3)
    expected = np.stack((clean, clean, clean), axis=1)
    for t in (0, 1, 5):
        reference = shared + 4*t
        native = np.stack((clean + 2*reference + 5, clean + .5*reference - 3, reference), axis=1)
        native.setflags(write=False)
        prepared = native[:, [1, 0, 1]]
        np.testing.assert_array_equal(preprocess_image(prepared, operations, native_reference=native), expected)
        np.testing.assert_array_equal(
            np.stack(list(preprocess_planes(native, [1, 0, 1], operations, native_reference=native))), expected,
        )

    contaminated = native.copy()
    contaminated[:, 2, :, 4] += 14
    result = preprocess_image(prepared, operations, native_reference=contaminated)
    np.testing.assert_array_equal(result[:, 1, :, 4], clean[:, :, 4] - 28)
    assert np.min(result) < 0

    shifted = native.copy()
    shifted[:, 2] = np.roll(native[:, 2], 1, axis=-1)
    result = preprocess_image(prepared, operations, native_reference=shifted)
    np.testing.assert_array_equal(result[:, 1], clean + 2*(native[:, 2] - shifted[:, 2]))
    with pytest.raises(ValueError, match="matching native reference"):
        preprocess_image(prepared, operations)


@pytest.mark.parametrize("method", ["cellpose2D", "cellpose3D"])
def test_paired_reference_is_native_and_available_outside_model_channels(tmp_path, method):
    z, y, x = np.indices((2, 7, 9))
    clean = 16 + 2*z + x
    paired = (11 + y*x) + np.arange(3)[:, None, None, None] * 10
    movie = np.stack((paired, clean + 3*paired + 11), axis=2).astype(np.uint16)
    path = tmp_path / "source.ome.tif"
    tifffile.imwrite(path, movie, ome=True, photometric="minisblack", metadata={"axes": "TZCYX"})
    received = []

    def infer(image, **kwargs):
        received.append(np.squeeze(image).copy())
        return (np.ones(np.squeeze(image).shape, dtype=np.uint16),)

    opts = dict(method="background_subtraction", scope="plane", target_channels=[1],
                source_channels=[0], reference="frame", scale=3, offset=11)
    tracker = cellSegTrack(
        path, str(tmp_path / "results"), analysis_channel=1, preprocessing_args=[opts],
        segmentation_args=dict(method=method, model=SimpleNamespace(eval=infer), input_channels=[1]),
        concatenation3D_args=dict(do_3Dconcatenation=False),
    )
    tracker.cell_segmentation()
    np.testing.assert_array_equal(np.stack(received).reshape((3, *clean.shape)), np.broadcast_to(clean, (3, *clean.shape)))
    np.testing.assert_array_equal(tracker.hyperstack[0], movie[-1])
