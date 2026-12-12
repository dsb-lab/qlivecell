from threading import Lock

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.segmentation.preprocessing import check_preprocessing_args
from qlivecell.celltrack.core.segmentation.segmentation import cell_segmentation3D


@pytest.mark.parametrize("separate_reference", [False, True])
def test_custom_volume_protects_input_and_keeps_native_geometry(separate_reference):
    stack = np.arange(3 * 2 * 7 * 9, dtype=np.uint16).reshape(3, 2, 7, 9)
    original = stack.copy()
    reference = stack + 10 if separate_reference else stack
    native = reference.copy()
    expected = np.zeros((3, 7, 9), dtype=np.uint16)
    expected[[0, 2], 1:5, 1:5] = 7
    expected[[0, 2], 2, 2] = 0
    expected[[0, 2], 1:3, 4] = 0
    expected[[0, 2], 5, 7] = 7
    expected[1, 4, 6] = 50000

    def segment(volume, *, threshold):
        assert threshold == 100
        np.testing.assert_array_equal(volume, original)
        assert not np.shares_memory(volume, stack)
        volume.fill(0)
        return expected

    _, masks, labels = cell_segmentation3D(
        stack, {"method": "custom3D", "model": segment}, {"threshold": 100}, reference=reference,
    )
    actual = np.zeros_like(expected)
    for z, (plane, ids) in enumerate(zip(masks, labels)):
        for mask, label in zip(plane, ids):
            actual[z, mask[:, 1], mask[:, 0]] = label + 1
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(stack, original)
    np.testing.assert_array_equal(reference, native)


@pytest.mark.parametrize("scope, working_shape", [("plane", (2, 6, 8)), ("volume", (4, 6, 8))])
def test_custom_volume_restores_native_grid_after_preprocessing(scope, working_shape):
    stack = np.arange(2 * 3 * 3 * 4, dtype=np.uint16).reshape(2, 3, 3, 4)
    stack[:, 0] = stack[:, 0, :, ::-1]
    options = [
        {"method": "minmax_normalizer", "scope": "volume"},
        {"method": "spatial_resampling", "scope": scope, "scale": 2},
    ]
    operations = check_preprocessing_args(options, spatial_shape=(2, 3, 4), segment3D=True)

    def segment(volume):
        assert volume.shape == (working_shape[0], 3, *working_shape[1:])
        assert np.issubdtype(volume.dtype, np.floating)
        np.testing.assert_array_equal(volume[:, 0], volume[:, 2])
        assert volume[0, 0, 0, 0] < volume[0, 0, 0, -1]
        assert volume[0, 1, 0, 0] > volume[0, 1, 0, -1]
        assert volume.min() >= 0 and volume.max() <= 1
        raster = np.zeros(working_shape, dtype=np.uint16)
        raster[-1, 3, 5] = 9
        return raster

    _, masks, labels = cell_segmentation3D(
        stack, {"method": "custom3D", "model": segment}, {},
        channel_selection=[2, 0, 2], preprocessing_args=operations,
    )
    assert labels == [[], [8]]
    np.testing.assert_array_equal(masks[1][0], [[2, 1]])


@pytest.mark.parametrize("output, message", [
    (np.zeros((2, 3, 4), dtype=bool), "integer ZYX"),
    (np.zeros((2, 3, 4), dtype=float), "integer ZYX"),
    (np.zeros((3, 4), dtype=int), "matching ZYX"),
    (np.full((2, 3, 4), -1), "non-negative integers"),
    (np.full((2, 3, 4), 65536), "capacity"),
])
def test_custom_volume_rejects_invalid_labels(output, message):
    stack = np.ones((2, 1, 3, 4), dtype=np.uint16)
    args = {"method": "custom3D", "model": lambda image: output}
    with pytest.raises((ValueError, OverflowError), match=message):
        cell_segmentation3D(stack, args, {})


def test_custom_volume_rejects_unsampled_negative_label():
    stack = np.ones((2, 1, 3, 4), dtype=np.uint16)
    operations = check_preprocessing_args([
        {"method": "spatial_resampling", "scope": "volume", "scale": 2},
    ], spatial_shape=(2, 3, 4), segment3D=True)

    def segment(volume):
        raster = np.zeros((4, 6, 8), dtype=int)
        raster[0, 0, 0] = -1
        return raster

    with pytest.raises(ValueError, match="non-negative integers"):
        cell_segmentation3D(stack, {"method": "custom3D", "model": segment}, {},
                            preprocessing_args=operations)


def test_custom_volume_reopens_without_callable(tmp_path):
    source = tmp_path / "source.ome.tif"
    image = np.full((2, 3, 7, 9), 100, dtype=np.uint16)
    tifffile.imwrite(source, image, ome=True, photometric="minisblack", metadata={"axes": "TZYX"})
    raster = np.zeros((3, 7, 9), dtype=np.uint16)
    raster[[0, 2], 2:5, 2:5] = 7
    raster[2, 3, 3] = 0

    class Predictor:
        def __init__(self):
            self.lock = Lock()
            self.calls = 0

        def __call__(self, volume):
            assert volume.shape == (3, 1, 7, 9)
            self.calls += 1
            return raster if self.calls == 1 else np.zeros_like(raster)

    model = Predictor()
    results = tmp_path / "results"
    tracker = cellSegTrack(source, str(results),
                           segmentation_args={"method": "custom3D", "model": model})
    tracker.cell_segmentation()
    np.testing.assert_array_equal(np.load(results / "0.npy"), raster)
    assert not np.load(results / "1.npy").any()
    reopened = cellSegTrack(source, str(results))
    reopened.load()
    assert model.calls == 2 and reopened.CT_info.args["seg_args"]["model"] is None
    assert [(cell.label, list(cell.times), list(cell.zs[0])) for cell in reopened.jitcells] == [(0, [0], [0, 2])]
    for z, mask in zip(reopened.jitcells[0].zs[0], reopened.jitcells[0].masks[0]):
        np.testing.assert_array_equal(mask, np.argwhere(raster[z] != 0)[:, ::-1])
