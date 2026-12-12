import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.segmentation.watershed import watershed2D


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_watershed_splits_touching_disks(dtype):
    y, x = np.ogrid[:71, :101]
    left = (y - 34)**2 + (x - 37)**2
    right = (y - 34)**2 + (x - 57)**2
    foreground = (left <= 14**2) | (right <= 13**2)
    truth = np.where(foreground, np.where(left <= right, 1, 2), 0)
    image = (foreground * 100).astype(dtype)
    before = image.copy()
    labels = watershed2D(image[None], 50, min_distance=8)
    np.testing.assert_array_equal(labels > 0, foreground)
    np.testing.assert_array_equal(image, before)
    assert np.unique(labels).tolist() == [0, 1, 2]
    first = labels[34, 37]
    second = labels[34, 57]
    assert first != second
    for target, label in ((1, first), (2, second)):
        expected = truth == target
        actual = labels == label
        assert np.count_nonzero(expected & actual) / np.count_nonzero(expected | actual) > .9


def test_watershed_keeps_concave_and_markerless_components():
    image = np.zeros((24, 35), dtype=np.uint16)
    image[2:9, 3:10] = 100
    image[2:6, 6:10] = 0
    image[5, 11] = 100
    labels = watershed2D(image[None], 50, min_distance=12)
    np.testing.assert_array_equal(labels > 0, image > 0)
    assert len(np.unique(labels)) == 3
    assert not watershed2D(image[None], 100).any()


def test_model_free_watershed_saves_and_reopens(tmp_path):
    source = tmp_path / "source.ome.tif"
    image = np.zeros((16, 23), dtype=np.uint16)
    image[3:8, 4:9] = 100
    image[11:14, 17:20] = 100
    tifffile.imwrite(source, image, ome=True, photometric="minisblack", metadata={"axes": "YX"})
    results = tmp_path / "results"
    tracker = cellSegTrack(source, str(results),
                           segmentation_args={"method": "watershed2D", "threshold": 50})
    tracker.cell_segmentation()
    labels = np.load(results / "0.npy")[0]
    np.testing.assert_array_equal(labels > 0, image > 0)
    assert labels.max() == 2
    reopened = cellSegTrack(source, str(results))
    reopened.load()
    assert len(reopened.jitcells) == 2


@pytest.mark.parametrize("min_distance", [0, True, 2.5])
def test_watershed_invalid_peak_distance(min_distance):
    with pytest.raises(ValueError, match="positive integer"):
        watershed2D(np.zeros((1, 4, 6)), 0, min_distance)
