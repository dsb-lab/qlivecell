from itertools import permutations
from unittest.mock import patch

import numpy as np
import pytest
import tifffile
from skimage.util import img_as_float32

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.segmentation.spatial_resampling import resample_image
from qlivecell.celltrack.core.segmentation.sobel import sobel2D, sobel_candidates


@pytest.mark.parametrize("shape", ["disk", "elongated", "thin", "irregular", "touching", "border", "weak", "empty"])
def test_sobel_detects_edges_on_nonsquare_planes(shape):
    y, x = np.ogrid[:48, :71]
    image = np.zeros((48, 71), np.uint8)
    disk = (y - 24)**2 + (x - 26)**2 < 10**2
    if shape == "disk":
        image[disk] = 220
    elif shape == "elongated":
        image[((y - 24) / 5)**2 + ((x - 30) / 17)**2 < 1] = 220
    elif shape == "thin":
        image[disk | ((abs(y-24) <= 1) & (x > 28) & (x < 53))] = 220
    elif shape == "irregular":
        image[disk & ~((y > 24) & (x > 26))] = 220
    elif shape == "touching":
        image[disk | ((y - 24)**2 + (x - 44)**2 < 10**2)] = 220
    elif shape == "border":
        image[(y - 22)**2 + x**2 < 10**2] = 220
    elif shape == "weak":
        image[disk] = 1
    original = image.copy()
    labels = sobel2D(image[None], low_threshold=.02, high_threshold=.08)
    assert labels.shape == image.shape and labels.dtype.kind == "i"
    np.testing.assert_array_equal(original, image)
    np.testing.assert_array_equal(labels, sobel2D(image[None], low_threshold=.02, high_threshold=.08))
    assert bool(labels.any()) == (shape not in ("weak", "empty"))
    if shape == "thin":
        assert labels[24, 49] != 0
    if shape == "irregular":
        assert labels[30, 32] == 0
    if shape == "border":
        assert labels[:, 0].any()


@pytest.mark.parametrize("dtype, count", [(np.uint8, 205), (np.uint16, 52685), (np.float32, .8)])
def test_sobel_preserves_dtype_range_conversion(dtype, count):
    image = np.zeros((31, 48), dtype=dtype)
    image[6:20, 10:34] = count
    np.testing.assert_array_equal(sobel2D(image[None]), sobel2D(img_as_float32(image)[None]))
    assert sobel2D(image[None]).any()


def test_sobel_keeps_the_external_ring_footprint(capsys):
    y, x = np.ogrid[:65, :94]
    d = (y - 32)**2 + (x - 29)**2
    image = ((d <= 20**2) & (d > 8**2)).astype(np.float32)
    image[(y - 30)**2 + (x - 73)**2 <= 9**2] = 1
    candidates = sobel_candidates(image, .01, .05, 10)
    assert len(candidates) == 3
    claims = sum(np.count_nonzero((rows == 32) & (cols == 29)) for _, rows, cols in candidates)
    assert claims == 2
    expected = np.zeros_like(image, dtype=np.int32)
    for label, rows, cols in candidates:
        if not (np.any((rows == 32) & (cols == 29)) and len(rows) < 500):
            expected[rows, cols] = label
    actual = sobel2D(image[None])
    np.testing.assert_array_equal(actual, expected)
    assert actual[32, 29] != 0 and len(np.unique(actual)) == 3
    assert "rejected" not in capsys.readouterr().out


def test_sobel_model_free_run_and_reopen(tmp_path):
    source = tmp_path / "source.ome.tif"
    image = np.zeros((24, 34), dtype=np.uint8)
    image[7:18, 8:22] = 160
    tifffile.imwrite(source, image, ome=True, photometric="minisblack", metadata={"axes": "YX"})
    results = tmp_path / "results"
    tracker = cellSegTrack(source, str(results),
                           segmentation_args={"method": "sobel2D", "min_component_area": 5})
    tracker.cell_segmentation()
    labels = np.load(results / "0.npy")[0]
    np.testing.assert_array_equal(labels > 0, sobel2D(image[None], min_component_area=5) > 0)
    reopened = cellSegTrack(source, str(results))
    reopened.load()
    assert len(reopened.jitcells) == 1


@pytest.mark.parametrize("rectangles, kept, rejected", [
    ([(2, 1, 4, 1, 4), (7, 1, 4, 5, 8)], [2, 7], 0),
    ([(7, 1, 4, 1, 4), (2, 1, 4, 1, 4)], [2], 0),
    ([(2, 1, 4, 1, 4), (7, 2, 3, 2, 3)], [2], 0),
    ([(9, 0, 7, 0, 7), (7, 1, 6, 1, 6), (2, 2, 4, 2, 4)], [9], 0),
    ([(2, 1, 5, 1, 5), (7, 2, 6, 3, 7)], [], 2),
    ([(2, 1, 5, 0, 4), (7, 1, 5, 3, 7), (9, 1, 5, 6, 10)], [], 3),
    ([(9, 1, 7, 1, 7), (2, 2, 4, 2, 4), (5, 3, 8, 4, 8),
      (7, 1, 3, 10, 12)], [7], 2),
    ([(9, 0, 8, 0, 8), (2, 2, 5, 1, 5), (5, 3, 7, 3, 7),
      (7, 1, 3, 10, 12)], [9, 7], 0),
], ids=["disjoint", "identical", "contained", "nested", "partial", "chain",
        "contained-and-conflicting", "contained-pair-overlap"])
def test_sobel_ownership_is_order_independent(rectangles, kept, rejected, capsys):
    image = np.zeros((1, 10, 13), dtype=np.uint16)
    expected = np.zeros((10, 13), dtype=np.int32)
    candidates = []
    for label, y0, y1, x0, x1 in rectangles:
        rows, cols = np.mgrid[y0:y1, x0:x1]
        candidates.append((label, rows.ravel(), cols.ravel()))
        if label in kept:
            expected[rows, cols] = label

    with patch("qlivecell.celltrack.core.segmentation.sobel.sobel_candidates") as fill:
        for order in permutations(candidates):
            fill.return_value = order
            np.testing.assert_array_equal(sobel2D(image), expected)
            output = capsys.readouterr().out
            if rejected:
                assert output.count(f"Sobel2D rejected {rejected} candidate(s) with partial overlap.") == 1
            else:
                assert "rejected" not in output


def test_sobel_plane_resampling_restores_native_grid(tmp_path):
    source = tmp_path / "source.ome.tif"
    image = np.zeros((16, 23), dtype=np.uint16)
    image[4:11, 6:15] = 40000
    tifffile.imwrite(source, image, ome=True, photometric="minisblack", metadata={"axes": "YX"})
    results = tmp_path / "results"
    tracker = cellSegTrack(
        source, str(results),
        segmentation_args=dict(method="sobel2D", low_threshold=600, high_threshold=1200),
        preprocessing_args=[dict(method="spatial_resampling", scope="plane", scale=2)],
    )
    tracker.cell_segmentation()
    working = resample_image(image[None], (32, 46))
    masks = sobel2D(working, low_threshold=600, high_threshold=1200)
    assert np.unique(masks).tolist() == [0, 1]
    np.testing.assert_array_equal(np.load(results / "0.npy")[0], masks[1::2, 1::2])


def test_sobel_partial_conflict_does_not_stop_a_movie(tmp_path, capsys):
    source = tmp_path / "source.ome.tif"
    image = np.full((3, 10, 13), 100, dtype=np.uint16)
    tifffile.imwrite(source, image, ome=True, photometric="minisblack", metadata={"axes": "TYX"})
    fills = []
    for label, y0, y1, x0, x1 in [(2, 1, 5, 0, 4), (7, 1, 5, 3, 7), (9, 5, 8, 9, 12)]:
        rows, cols = np.mgrid[y0:y1, x0:x1]
        fills.append((label, rows.ravel(), cols.ravel()))

    results = tmp_path / "results"
    tracker = cellSegTrack(source, str(results), segmentation_args={"method": "sobel2D"})
    with patch("qlivecell.celltrack.core.segmentation.sobel.sobel_candidates",
               side_effect=[fills, fills[:2], fills[2:]]):
        tracker.cell_segmentation()
    assert capsys.readouterr().out.count("Sobel2D rejected 2 candidate(s) with partial overlap.") == 2

    expected = np.zeros((1, 10, 13), dtype=np.uint16)
    expected[:, 5:8, 9:12] = 1
    np.testing.assert_array_equal(np.load(results / "0.npy"), expected)
    assert not np.load(results / "1.npy").any()
    np.testing.assert_array_equal(np.load(results / "2.npy"), expected)
    reopened = cellSegTrack(source, str(results))
    reopened.load()
    np.testing.assert_array_equal(reopened.jitcells[0].times, [0, 2])
