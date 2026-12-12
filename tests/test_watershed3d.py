from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.segmentation.preprocessing import check_preprocessing_args
from qlivecell.celltrack.core.segmentation.segmentation import (
    cell_segmentation3D, check_segmentation_args, fill_segmentation_args,
)
from qlivecell.celltrack.core.segmentation.spatial_resampling import resample_image, restore_native_labels
from qlivecell.celltrack.core.segmentation.watershed import watershed3D


@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
def test_watershed_separates_anisotropic_touching_volumes(dtype):
    z, y, x = np.ogrid[:17, :61, :81]
    first = (3 * (z - 8))**2 + (y - 29)**2 + (x - 28)**2
    second = (3 * (z - 8))**2 + (y - 29)**2 + (x - 48)**2
    foreground = (first <= 13**2) | (second <= 13**2)
    truth = np.where(foreground, np.where(first <= second, 1, 2), 0)
    image = (foreground * 100).astype(dtype)
    native = image.copy()
    labels = watershed3D(image[:, None], 50, min_distance=7, spacing=(3, 1, 1))
    np.testing.assert_array_equal(image, native)
    np.testing.assert_array_equal(labels != 0, foreground)
    assert len(np.unique(labels)) == 3
    assert labels[8, 29, 28] != labels[8, 29, 48]
    for target, label in ((1, labels[8, 29, 28]), (2, labels[8, 29, 48])):
        a, b = labels == label, truth == target
        assert np.count_nonzero(a & b) / np.count_nonzero(a | b) > .9


def test_watershed_volume_native_reconstruction():
    stack = np.zeros((3, 2, 6, 8), dtype=np.uint16)
    stack[:, 1, 2:5, 2:5] = 100
    args, kwargs = fill_segmentation_args({"method": "watershed3D", "threshold": 50})
    operations = check_preprocessing_args([
        {"method": "spatial_resampling", "scope": "plane", "scale": 2}
    ], voxel_size=(1, 1, 1), spatial_shape=(3, 6, 8), segment3D=True)
    _, masks, labels = cell_segmentation3D(stack, args, kwargs, channel_selection=[1],
                                           preprocessing_args=operations, voxel_size=(1, 1, 1))
    assert labels == [[0], [0], [0]]
    expected = np.argwhere(stack[0, 1] > 0)[:, ::-1]
    for mask, in masks:
        np.testing.assert_array_equal(mask, expected)


def test_model_free_watershed_volume_saves_and_reopens(tmp_path):
    source = tmp_path / "source.ome.tif"
    image = np.zeros((5, 20, 32), dtype=np.uint16)
    image[1:4, 3:8, 4:9] = 100
    image[1:4, 11:17, 18:25] = 100
    tifffile.imwrite(source, image, ome=True, photometric="minisblack", metadata={"axes": "ZYX"})
    options = dict(method="watershed3D", threshold=50, min_distance=6)
    results = tmp_path / "results"
    tracker = cellSegTrack(source, str(results), segmentation_args=options,
                           calibration={"voxel_size_um": (2, 1, 1)})
    tracker.cell_segmentation()
    raster = np.load(results / "0.npy")
    np.testing.assert_array_equal(raster > 0, image > 0)
    assert raster.max() == 2
    reopened = cellSegTrack(source, str(results))
    reopened.load()
    assert len(reopened.jitcells) == 2
    assert all(list(cell.zs[0]) == [1, 2, 3] for cell in reopened.jitcells)


@pytest.mark.parametrize("spacing", [(1, 2), (0, 1, 1), (np.nan, 2, 2)])
def test_invalid_watershed_spacing(spacing):
    with pytest.raises(ValueError, match="positive finite ZYX"):
        watershed3D(np.zeros((2, 1, 4, 6)), 0, spacing=spacing)


def test_empty_watershed_volume():
    raster = watershed3D(np.zeros((2, 1, 4, 6)), 0)
    assert raster.shape == (2, 4, 6) and raster.dtype.kind in "iu" and not raster.any()


@pytest.mark.parametrize("voxel_size, operation, working_shape, spacing", [
    ((.5, .5, .5), None, (7, 11, 13), (.5, .5, .5)),
    ((3, 1, 1), None, (7, 11, 13), (3, 1, 1)),
    ((3, 1, 1), dict(method="spatial_resampling", scope="plane", scale=(2, 1)),
     (7, 22, 13), (3, .5, 1)),
    ((3, 1, 1), dict(method="spatial_resampling", scope="volume", scale=(2, 1, 2)),
     (14, 11, 26), (1.5, 1, .5)),
    ((3, 1, 1), dict(method="isotropization", scope="volume", target_spacing_um=1),
     (21, 11, 13), (1, 1, 1)),
    ((2.4, .7, 1.1), dict(method="isotropization", scope="volume", target_spacing_um=1),
     (17, 8, 14), (16.8 / 17, 7.7 / 8, 14.3 / 14)),
    ((None, None, None), None, (7, 11, 13), None),
    ((None, 1, 1), dict(method="spatial_resampling", scope="plane", scale=2),
     (7, 22, 26), None),
], ids=["isotropic", "anisotropic", "plane", "volume", "isotropization",
        "rounded-isotropization", "uncalibrated", "partial-after-plane"])
def test_watershed_automatic_spacing_matches_explicit(tmp_path, voxel_size, operation, working_shape, spacing):
    z, y, x = np.ogrid[:7, :11, :13]
    left = (z - 3)**2 + (y - 5)**2 + (x - 4)**2 <= 3**2
    right = (z - 3)**2 + (y - 5)**2 + (x - 9)**2 <= 3**2
    image = (100 * (left | right)).astype(np.uint16)
    source = tmp_path / "source.ome.tif"
    metadata = {"axes": "ZYX"}
    for axis, value in zip("ZYX", voxel_size):
        if value is not None:
            metadata[f"PhysicalSize{axis}"] = value
    tifffile.imwrite(source, image, ome=True, photometric="minisblack", metadata=metadata)

    options = dict(method="watershed3D", threshold=50, min_distance=3)
    results = tmp_path / "results"
    tracker = cellSegTrack(source, str(results), segmentation_args=options,
                           preprocessing_args=[] if operation is None else [operation])
    with patch("qlivecell.celltrack.core.segmentation.segmentation.watershed3D", wraps=watershed3D) as predict:
        tracker.cell_segmentation()
    predict.assert_called_once()
    actual_spacing = predict.call_args.kwargs["spacing"]
    if spacing is None:
        assert actual_spacing is None
    else:
        assert actual_spacing == pytest.approx(spacing)
    expected_input = resample_image(image[:, None], working_shape)
    np.testing.assert_array_equal(predict.call_args.args[0], expected_input)
    expected = watershed3D(expected_input, 50, min_distance=3, spacing=spacing)
    if working_shape != image.shape:
        expected, _ = restore_native_labels(expected, image.shape)
    np.testing.assert_array_equal(np.load(results / "0.npy"), expected)
    assert options == {"method": "watershed3D", "threshold": 50, "min_distance": 3}
    assert tracker._seg_method_args == {"threshold": 50, "min_distance": 3}


def test_watershed_spacing_is_resolved_by_qlivecell():
    with pytest.raises(ValueError, match="requires a foreground threshold"):
        check_segmentation_args({"method": "watershed3D"})
    options = {"method": "watershed3D", "threshold": 50, "spacing": (3, 1, 1)}
    with pytest.raises(Exception, match="key spacing is not a correct argument"):
        fill_segmentation_args(options)
