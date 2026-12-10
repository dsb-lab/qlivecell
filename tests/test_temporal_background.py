from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack, estimate_temporal_background
from qlivecell.celltrack.core.segmentation.temporal_background import _estimate_tiff_background


@pytest.mark.parametrize("percentile", [0, 1, 25.5, 50, 100])
def test_exact_temporal_percentiles_match_full_numpy_calculation(percentile):
    rng = np.random.default_rng(42)
    movie = rng.integers(10, 30000, (7, 2, 3, 11, 13), dtype=np.uint16)
    movie.setflags(write=False)
    times, channels = [5, 0, 2, 4], [2, 0, 2]
    selected = movie[times][:, :, channels]
    expected = np.percentile(selected, percentile, axis=0, method="linear")
    for rows in (1, 4, 20):
        actual = estimate_temporal_background(movie, channels, percentile, times, tile_rows=rows)
        assert actual.dtype == (movie.dtype if percentile == 0 else np.float64)
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("layout", ["compressed movie", "mapped movie", "files"])
@pytest.mark.parametrize("percentile", [0, 37])
def test_tiff_estimation_matches_native_array(tmp_path, layout, percentile):
    movie = np.arange(4*2*3*7*11, dtype=np.uint16).reshape((4, 2, 3, 7, 11))
    files = None
    if layout == "files":
        path = tmp_path
        files = []
        for index, frame in enumerate(movie):
            file = tmp_path / f"t{index+7}.ome.tif"
            tifffile.imwrite(file, frame, ome=True, photometric="minisblack", metadata={"axes": "ZCYX"},
                             compression="zlib")
            files.append(file)
    else:
        path = tmp_path / "source.ome.tif"
        tifffile.imwrite(path, movie, ome=True, photometric="minisblack", metadata={"axes": "TZCYX"},
                         compression="zlib" if layout == "compressed movie" else None)
    actual = _estimate_tiff_background(path, None, files, [2, 1], (0, 3, 2), percentile, 3)
    expected = np.percentile(movie[[0, 3, 2]][:, :, [2, 1]], percentile, axis=0, method="linear")
    np.testing.assert_array_equal(actual, expected)


def test_temporal_estimation_rejects_bad_times_and_counts_and_exposes_persistent_loss():
    movie = np.full((5, 1, 2, 3, 9), 20, dtype=np.uint16)
    movie[:, 0, 0, 1, 0] += 60
    for t in range(len(movie)):
        movie[t, 0, 0, 1, t + 2] += 30
    bg = estimate_temporal_background(movie, [0], 5)
    assert bg[0, 0, 1, 0] == 80
    assert bg[0, 0, 1, 2] == 20
    assert movie[0, 0, 0, 1, 2] - bg[0, 0, 1, 2] == 30
    with pytest.raises(ValueError, match="distinct"):
        estimate_temporal_background(movie, [0], times=[1, 1])
    with pytest.raises(ValueError, match="valid dense"):
        estimate_temporal_background(movie, [0], times=[5])
    invalid = movie.astype(float)
    invalid[1, 0, 0, 1, 1] = np.inf
    with pytest.raises(ValueError, match="finite"):
        estimate_temporal_background(invalid, [0], 37)


def test_temporal_preflight_is_reused_and_independent_of_review_batches(tmp_path):
    z, y, x = np.indices((2, 6, 9))
    source = np.stack([30 + z + y + x + t*8 for t in range(5)])
    target = np.stack([70 + 2*z + x + t for t in range(5)])
    movie = np.stack((target, source), axis=2).astype(np.uint16)
    path = tmp_path / "source.ome.tif"
    tifffile.imwrite(path, movie, ome=True, photometric="minisblack", metadata={"axes": "TZCYX"})
    options = dict(method="background_subtraction", scope="plane", target_channels=[0],
                   source_channels=[1], times=[0, 2, 4], percentile=25)
    expected_bg = 38 + z + y + x
    received = []

    def infer(image, **kwargs):
        received.append(np.squeeze(image).copy())
        return (np.ones((6, 9), dtype=np.uint16),)

    for size, overlap in ((3, 1), (4, 2)):
        tracker = cellSegTrack(
            path, str(tmp_path / f"saved{size}"), analysis_channel=1, preprocessing_args=[options, dict(options, scale=.5)],
            segmentation_args=dict(method="cellpose2D", model=SimpleNamespace(eval=infer), input_channels=[0]),
            batch_args=dict(batch_size=size, batch_overlap=overlap),
            concatenation3D_args=dict(do_3Dconcatenation=False),
        )
        with patch("qlivecell.celltrack.core.segmentation.temporal_background._estimate_tiff_background",
                   wraps=_estimate_tiff_background) as estimate:
            tracker.cell_segmentation()
        assert estimate.call_count == 1
        np.testing.assert_array_equal(np.stack(received).reshape(target.shape), target - 1.5 * expected_bg)
        np.testing.assert_array_equal(tracker.hyperstack[0], movie[-1])
        received.clear()
