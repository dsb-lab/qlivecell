from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.segmentation.preprocessing import check_preprocessing_args
from qlivecell.celltrack.core.segmentation.segmentation import cell_segmentation3D, fill_segmentation_args
from qlivecell.celltrack.core.segmentation.spatial_resampling import resample_image, restore_native_labels


def test_spatial_resolution_preserves_extent_with_explicit_rounding():
    scale = dict(method="spatial_resampling", scope="plane", scale=(1.5, .5))
    options = dict(spatial_shape=(3, 5, 9), voxel_size=(2.4, .7, 1.1))
    operation, = check_preprocessing_args([scale], **options)
    assert operation["shape"] == (8, 5)
    np.testing.assert_allclose(operation["voxel_size_um"], (3.5 / 8, 9.9 / 5))

    iso = dict(method="isotropization", scope="volume", target_spacing_um=.7)
    operation, = check_preprocessing_args([iso], **options)
    assert operation["shape"] == (10, 5, 14)
    np.testing.assert_allclose(operation["voxel_size_um"], (.72, .7, 9.9 / 14))


@pytest.mark.parametrize("operations,options,message", [
    ([dict(method="isotropization", scope="plane", target_spacing_um=.2)], {}, "known native spacing"),
    ([dict(method="isotropization", scope="volume", target_spacing_um=1.)], {"segment3D": False}, "direct 3D"),
    ([dict(method="spatial_resampling", scope="volume", scale=(.1, 1., 1.))], {}, "leave multiple Z"),
    ([dict(method="spatial_resampling", scope="plane", scale=2)], {"make_isotropic": True}, "legacy"),
    ([dict(method="spatial_resampling", scope="plane", scale=(1, 2, 3))], {}, "YX"),
    ([dict(method="spatial_resampling", scope="plane", scale=np.array(2))], {}, "finite positive"),
    ([dict(method="spatial_resampling", scope="plane", scale=2, target_spacing_um=1)], {}, "exactly one"),
    ([dict(method="spatial_resampling", scope="plane", scale=2),
      dict(method="spatial_resampling", scope="plane", scale=2)], {}, "must be last"),
    ([dict(method="spatial_resampling", scope="plane", scale=2),
      dict(method="gaussian", scope="plane", sigma=1, sigma_units="px")], {}, "must be last"),
])
def test_spatial_configuration_errors(operations, options, message):
    with pytest.raises(ValueError, match=message):
        check_preprocessing_args(operations, spatial_shape=(3, 5, 9), **options)


def test_centered_volume_ramp_and_channels_are_independent():
    z, y, x = np.indices((3, 4, 5))
    ramp = 10 + 3*z + 2*y - x
    observation = np.stack((ramp, np.full(ramp.shape, -50)), axis=1).astype(float)
    native = observation.copy()
    shape = (5, 7, 9)
    work = resample_image(observation, shape)
    zz, yy, xx = np.indices(shape)
    z_native = np.clip((zz + .5) * 3 / 5 - .5, 0, 2)
    y_native = np.clip((yy + .5) * 4 / 7 - .5, 0, 3)
    x_native = np.clip((xx + .5) * 5 / 9 - .5, 0, 4)
    np.testing.assert_allclose(work[:, 0], 10 + 3*z_native + 2*y_native - x_native, rtol=0, atol=1e-14)
    np.testing.assert_allclose(work[:, 1], -50, rtol=0, atol=3e-14)
    np.testing.assert_array_equal(observation, native)


@pytest.mark.parametrize("dtype,expected", [(np.uint16, np.float32), (np.float16, np.float32),
                                            (np.float32, np.float32), (np.uint32, np.float64)])
def test_resampling_float_precision_and_antialiasing(dtype, expected):
    y, x = np.indices((24, 30))
    image = (100 * (x % 2))[None].astype(dtype)
    up = resample_image(image, (48, 60))
    result = resample_image(image, (12, 10))
    assert up.dtype == result.dtype == expected
    assert np.isfinite(result).all() and result.min() >= 0 and result.max() <= 100
    # Without the shrink-axis prefilter these centers sample alternating 0 and 100.
    assert np.ptp(result[0, 3, 2:-2]) < 5
    np.testing.assert_array_equal(image, (100 * (x % 2))[None])


def test_nearest_coordinates_ties_and_wide_integer_labels_are_exact():
    working = np.arange(12*6, dtype=np.uint64).reshape(12, 6) + 2**54
    native, lost = restore_native_labels(working, (5, 7))
    expected = working[np.ix_([1, 3, 6, 8, 10], [0, 1, 2, 3, 3, 4, 5])]
    np.testing.assert_array_equal(native, expected)
    assert native.dtype == np.uint64
    assert lost == 72 - 30


def test_native_size_and_loss_are_separate_and_keep_disconnected_label():
    working = np.zeros((8, 10), dtype=np.uint16)
    working[0, 0] = 63  # no native sample
    working[1:3, 1:3] = 7  # four working pixels, one native pixel
    working[5, 5:8:2] = 21
    working[7, 9] = 21
    working[3:7, 1] = 12  # remains distinct from 21
    expected = np.zeros((4, 5), dtype=np.uint16)
    expected[2, 2:4] = expected[3, 4] = 21
    native, lost = restore_native_labels(working, (4, 5), min_size=3)
    assert lost == 1
    np.testing.assert_array_equal(native, expected)

    # A one-pixel working instance spans four native pixels after downsampling.
    smaller = np.zeros((4, 5), dtype=np.uint16)
    smaller[1, 3] = 9
    native, lost = restore_native_labels(smaller, (8, 10), min_size=3)
    expected = np.zeros((8, 10), dtype=np.uint16)
    expected[2:4, 6:8] = 9
    assert lost == 0
    np.testing.assert_array_equal(native, expected)


@pytest.mark.parametrize("method", ["cellpose2D", "cellpose3D"])
def test_cellpose_moves_minimum_count_to_native_grid(method):
    plane = np.zeros((4, 5), dtype=np.uint16)
    plane[1, 3] = 9
    volume = method.endswith("3D")
    raster = np.stack((plane, plane)) if volume else plane
    native = np.full((2, 1, 8, 10), 80, dtype=np.uint16)
    inputs = []

    def infer(image, min_size=6, **kwargs):
        inputs.append((image.shape, min_size))
        if min_size > 0 and np.count_nonzero(raster) < min_size:
            return np.zeros_like(raster), {}
        return raster, {}

    minimum = 6 if volume else 3
    args, model_args = fill_segmentation_args(dict(method=method, model=SimpleNamespace(eval=infer), min_size=minimum))
    operations = check_preprocessing_args(
        [dict(method="spatial_resampling", scope="plane", scale=.5)], spatial_shape=(2, 8, 10),
    )
    _, masks, labels = cell_segmentation3D(native, args, model_args, preprocessing_args=operations)
    assert inputs == ([((2, 1, 4, 5), -1)] if volume else [((1, 4, 5), -1)] * 2)
    assert labels == ([[8], [8]] if volume else None)
    for plane_masks in masks:
        assert len(plane_masks) == 1
        np.testing.assert_array_equal(plane_masks[0], [[6, 2], [7, 2], [6, 3], [7, 3]])
    assert model_args["min_size"] == minimum
    np.testing.assert_array_equal(native, 80)


def test_loss_is_summarized_for_all_planes_and_empty_segmentation_is_valid():
    native = np.full((3, 1, 4, 5), 80, dtype=np.uint16)
    work = np.zeros((8, 10), dtype=np.uint16)
    work[0, 0] = 21
    operations = check_preprocessing_args(
        [dict(method="spatial_resampling", scope="plane", scale=2)], spatial_shape=(3, 4, 5),
    )
    model = SimpleNamespace(predict_instances=lambda image, **kwargs: (work, {}))
    args, method_args = fill_segmentation_args(dict(method="stardist2D", model=model))
    with pytest.warns(UserWarning, match=r"dropped 3 2D instance.*observation 4") as caught:
        output = cell_segmentation3D(native, args, method_args, preprocessing_args=operations, time_index=4)
    assert output == ([[], [], []], [[], [], []], None)
    assert len(caught) == 1


@pytest.mark.parametrize("scale", [None, 1])
def test_native_or_identity_pipeline_passes_backend_size_through(scale):
    image = np.full((1, 1, 4, 5), 80, dtype=np.uint16)
    seen = []

    def infer(frame, min_size=17, **kwargs):
        seen.append((frame.shape, frame.dtype, min_size))
        return np.ones((4, 5), dtype=np.uint16), {}

    args, method_args = fill_segmentation_args(dict(method="cellpose2D", model=SimpleNamespace(eval=infer)))
    options = [] if scale is None else [dict(method="spatial_resampling", scope="plane", scale=scale)]
    resolved = check_preprocessing_args(options, spatial_shape=(1, 4, 5))
    cell_segmentation3D(image, args, method_args, preprocessing_args=resolved)
    assert seen == [((1, 4, 5), np.uint16, 17)]


def test_tracker_returns_native_rasters_and_uses_native_background_across_batches(tmp_path):
    z, y, x = np.indices((2, 6, 8))
    bg = 80 + z + y*x
    signal = np.full((4, 2, 6, 8), 70, dtype=np.uint16)
    source = np.stack((signal + bg, np.full_like(signal, 100)), axis=2).astype(np.uint16)
    movie = tmp_path / "source.ome.tif"
    tifffile.imwrite(movie, source, ome=True, photometric="minisblack", metadata={"axes": "TZCYX"})
    before = movie.read_bytes()
    options = [
        dict(method="background_subtraction", scope="plane", target_channels=[0], background=bg,
             background_axes="ZYX"),
        dict(method="spatial_resampling", scope="plane", scale=2),
    ]
    outputs = []
    for size, overlap in ((3, 1), (3, 2), (2, 1)):
        calls = []

        def infer(image, min_size=3, **kwargs):
            np.testing.assert_array_equal(image, 70)
            assert image.shape == (1, 12, 16) and min_size == -1
            calls.append(True)
            raster = np.zeros((12, 16), dtype=np.uint16)
            if len(calls) <= 2:
                raster[0, 0] = 4
            else:
                raster[3:7, 3:7] = 6
            return raster, {}

        save = tmp_path / f"results{size}-{overlap}"
        tracker = cellSegTrack(
            movie, str(save), analysis_channel=1, preprocessing_args=options,
            segmentation_args=dict(method="cellpose2D", model=SimpleNamespace(eval=infer), input_channels=[0]),
            batch_args=dict(batch_size=size, batch_overlap=overlap),
            concatenation3D_args=dict(do_3Dconcatenation=False),
        )
        with pytest.warns(UserWarning, match="dropped 2 2D") as caught:
            tracker.cell_segmentation()
        assert len(caught) == 1 and len(calls) == 8
        rasters = [np.load(save / f"{index}.npy") for index in range(4)]
        expected = np.zeros((2, 6, 8), dtype=np.uint16)
        np.testing.assert_array_equal(rasters[0], expected)
        expected[0, 1:3, 1:3] = 1
        expected[1, 1:3, 1:3] = 2
        for raster in rasters[1:]:
            np.testing.assert_array_equal(raster, expected)
        np.testing.assert_array_equal(tracker.hyperstack[0], source[-1])
        tracker.load()
        tracker.set_batch(batch_number=1, force=True, plotting=False)
        assert len(calls) == 8
        outputs.append(rasters)
    for other in outputs[1:]:
        np.testing.assert_array_equal(outputs[0], other)
    assert movie.read_bytes() == before


def test_direct_cellpose_uses_native_default_size_and_rejects_mismatched_grid():
    image = np.full((1, 1, 8, 10), 80, dtype=np.uint16)
    calls = []

    def infer(frame, min_size=3, **kwargs):
        calls.append(min_size)
        raster = np.zeros((4, 5), dtype=np.uint16)
        raster[1, 3] = 4
        return raster, {}

    args = dict(method="cellpose2D", model=SimpleNamespace(eval=infer))
    options = [dict(method="spatial_resampling", scope="plane", scale=.5)]
    resolved = check_preprocessing_args(options, spatial_shape=(1, 8, 10))
    _, masks, _ = cell_segmentation3D(image, args, {}, preprocessing_args=resolved)
    assert calls == [-1] and len(masks[0][0]) == 4
    with pytest.raises(ValueError, match="configured native grid"):
        cell_segmentation3D(image[..., :-1], args, {}, preprocessing_args=resolved)
    assert calls == [-1]


def test_volume_isotropization_preserves_native_ids_after_size_filter():
    image = np.full((3, 1, 5, 6), 300, dtype=np.uint16)
    seen = []

    def infer(frame, min_size=3, **kwargs):
        seen.append((frame.shape, min_size))
        raster = np.zeros((6, 5, 6), dtype=np.uint16)
        raster[0, 0, 0] = 99
        raster[1:6:2, 1, 1] = 14  # three native voxels in separate planes
        raster[3, 2:4, 4] = 5     # only two native voxels
        return raster, {}

    seg, method = fill_segmentation_args(dict(method="cellpose3D", model=SimpleNamespace(eval=infer)))
    options = [dict(method="isotropization", scope="volume", target_spacing_um=1.)]
    resolved = check_preprocessing_args(options, voxel_size=(2., 1., 1.), spatial_shape=(3, 5, 6))
    with pytest.warns(UserWarning, match=r"dropped 1 3D instance"):
        _, masks, labels = cell_segmentation3D(image, seg, method, preprocessing_args=resolved)
    assert seen == [((6, 1, 5, 6), -1)]
    assert labels == [[13], [13], [13]]
    for plane in masks:
        np.testing.assert_array_equal(plane[0], [[1, 1]])


def test_direct_3d_time_lapse_projects_before_saving_and_can_reopen_empty(tmp_path):
    source = np.stack([np.full((3, 5, 6), 300 + 50*t, np.uint16) for t in range(3)])
    movie = tmp_path / "volume.ome.tif"
    tifffile.imwrite(movie, source, ome=True, photometric="minisblack", metadata={"axes": "TZYX"})
    seen = []

    def infer(frame, min_size=3, **kwargs):
        assert frame.shape == (6, 1, 5, 6) and min_size == -1
        seen.append(int(frame[0, 0, 0, 0]))
        raster = np.zeros((6, 5, 6), dtype=np.uint16)
        raster[0, 0, 0] = 4
        if len(seen) != 1:
            raster[1::2, 1, 1] = 9
        return raster, {}

    save = tmp_path / "results"
    tracker = cellSegTrack(
        movie, str(save), calibration=dict(voxel_size_um=(2., 1., 1.)),
        segmentation_args=dict(method="cellpose3D", model=SimpleNamespace(eval=infer)),
        preprocessing_args=[dict(method="isotropization", scope="volume", target_spacing_um=1.)],
        batch_args=dict(batch_size=2, batch_overlap=1),
    )
    with pytest.warns(UserWarning, match=r"dropped 1 3D instance") as caught:
        tracker.cell_segmentation()
    assert len(caught) == 3 and seen == [300, 350, 400]
    expected = np.zeros((3, 5, 6), dtype=np.uint16)
    np.testing.assert_array_equal(np.load(save / "0.npy"), expected)
    expected[:, 1, 1] = 9
    for t in (1, 2):
        np.testing.assert_array_equal(np.load(save / f"{t}.npy"), expected)
    np.testing.assert_array_equal(tracker.hyperstack[0, :, 0], source[-1])
    assert tracker.calibration["voxel_size_um"] == [2., 1., 1.]
    tracker.load()
    tracker.set_batch(batch_number=1, force=True, plotting=False)
    assert seen == [300, 350, 400]
