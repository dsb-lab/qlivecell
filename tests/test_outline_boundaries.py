import matplotlib.pyplot as plt
from matplotlib.backend_bases import NavigationToolbar2
import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.tools.cell_tools import outline_from_mask_nb
from qlivecell.celltrack.core.tools.save_tools import read_split_times, save_metadata
from qlivecell.celltrack.core.tracking.tracking_tools import prepare_labels_stack_for_tracking
from test_cell_discontinuities import press
from test_join_cells import right_click


def rectangle(x, y, width, height):
    return {(i, j) for j in range(y, y + height) for i in range(x, x + width)}


def xy_array(points):
    return np.array(sorted(points, key=lambda p: p[::-1]), dtype=np.uint16).reshape(-1, 2)


def reference_boundary(mask):
    points = set(map(tuple, mask.tolist()))
    return xy_array({
        (x, y) for x, y in points
        if any(neighbor not in points for neighbor in
               ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)))
    })


@pytest.mark.parametrize(
    "points",
    [
        pytest.param(rectangle(0, 0, 6, 4), id="rectangle-at-image-edges"),
        pytest.param(rectangle(0, 0, 7, 7) - rectangle(4, 0, 3, 5), id="concave"),
        pytest.param(rectangle(0, 0, 9, 9) - rectangle(3, 3, 3, 3), id="hole"),
        pytest.param(rectangle(1, 2, 4, 4) | rectangle(9, 5, 3, 3), id="disconnected"),
        pytest.param(rectangle(0, 0, 4, 4) | rectangle(3000, 3000, 3, 3), id="distant"),
        pytest.param(rectangle(0, 0, 3, 3) - {(0, 0)}, id="diagonal-notch"),
        pytest.param(rectangle(0, 0, 5, 5) | {(x, 2) for x in range(5, 9)}, id="thin-tip"),
        pytest.param({(0, 0)}, id="singleton"),
        pytest.param({(x, 2) for x in range(8)}, id="collinear"),
        pytest.param(rectangle(65532, 0, 4, 4) | rectangle(0, 1, 4, 4), id="row-wrap"),
        pytest.param(rectangle(65532, 65532, 4, 4), id="maximum-packed-key"),
        pytest.param(set(), id="empty"),
    ],
)
def test_boundary_matches_four_neighbor_reference(points):
    mask = xy_array(points)
    original = mask.copy()
    expected = reference_boundary(mask)
    outline = outline_from_mask_nb(mask)

    np.testing.assert_array_equal(outline, expected)
    assert outline.dtype == np.uint16
    assert outline.flags.c_contiguous
    assert outline.shape == (len(expected), 2)
    assert not np.shares_memory(outline, mask)
    if len(outline):
        outline[0] = [11, 12]
        np.testing.assert_array_equal(outline_from_mask_nb(mask), expected)
    np.testing.assert_array_equal(mask, original)


def test_shuffled_duplicate_strided_wide_coordinates():
    ordered = xy_array(rectangle(2, 3, 6, 7) - rectangle(4, 5, 2, 3))
    shuffled = np.random.default_rng(42).permutation(ordered)
    storage = np.zeros((len(shuffled) + 3, 4), dtype=np.int64)
    mask = storage[:, ::2]
    mask[:] = np.concatenate((shuffled, shuffled[:3]))
    before = storage.copy()
    assert not mask.flags.c_contiguous

    np.testing.assert_array_equal(outline_from_mask_nb(mask), reference_boundary(ordered))
    np.testing.assert_array_equal(storage, before)


@pytest.mark.parametrize(
    "value, dtype",
    [
        (-1, np.int64),
        (65536, np.int64),
        (2**32, np.int64),
        (2**64 - 1, np.uint64),
        (1.5, np.float64),
        (-0.5, np.float64),
        (np.inf, np.float64),
        (np.nan, np.float64),
    ],
)
def test_invalid_coordinates_are_rejected(value, dtype):
    mask = np.array([[value, 1]], dtype=dtype)
    with pytest.raises(ValueError, match="Mask coordinates"):
        outline_from_mask_nb(mask)


def test_reload_renders_full_boundary_with_identical_rasters_and_tracking_hulls(tmp_path):
    raster = np.zeros((3, 1, 18, 26), dtype=np.uint16)
    ring = rectangle(1, 1, 11, 11) - rectangle(4, 4, 5, 5)
    lobe = rectangle(17, 5, 5, 5)
    nested = rectangle(5, 5, 3, 3)
    adjacent = {(12, 4)}
    for label, points in enumerate((ring | lobe, nested | adjacent), 1):
        x, y = zip(*points)
        raster[:, 0, y, x] = label

    movie = tmp_path / "movie.tif"
    images = np.arange(raster.size, dtype=np.uint16).reshape(raster.shape) + 1
    tifffile.imwrite(movie, images[:, 0], imagej=True, metadata={"axes": "TYX"})
    results = tmp_path / "labels"
    results.mkdir()
    for t, frame in enumerate(raster):
        np.save(results / f"{t}.npy", frame)
    original_files = [path.read_bytes() for path in sorted(results.glob("*.npy"))]
    labels_before, hulls_before, _ = prepare_labels_stack_for_tracking(raster)

    tracker = cellSegTrack(str(movie), str(results))
    save_metadata(tracker.metadata, tracker.path_to_save)
    tracker.load(restore_metadata=False)
    tracker.plot(block_plot=False)
    actions = tracker.PACP
    try:
        NavigationToolbar2(actions.fig.canvas)
        press(actions, "enter")
        expected_overlay = np.zeros(raster.shape[-2:], dtype=bool)
        for cell in tracker.jitcells:
            mask = xy_array(ring | lobe if cell.label == 0 else nested | adjacent)
            expected = reference_boundary(mask)
            np.testing.assert_array_equal(cell.masks[0][0], mask)
            np.testing.assert_array_equal(cell.outlines[0][0], expected)
            expected_overlay[expected[:, 1], expected[:, 0]] = True
        drawn = tracker._imshows_outlines[0].get_array()
        np.testing.assert_array_equal(drawn[..., 3] > 0, expected_overlay)

        press(actions, "j")
        right_click(actions, (2, 2))
        assert actions.list_of_cells == [[0, 0, 0]]
        right_click(actions, (18, 6))
        assert actions.list_of_cells == []
        right_click(actions, (4, 4))  # Background within the hole.
        assert actions.list_of_cells == []
        right_click(actions, (6, 6))
        assert actions.list_of_cells == [[1, 0, 0]]
        press(actions, "escape")
        press(actions, "u")
    finally:
        plt.close(actions.fig)

    assert [path.read_bytes() for path in sorted(results.glob("*.npy"))] == original_files
    saved = read_split_times(str(results), range(3), extension=".npy")
    np.testing.assert_array_equal(saved, raster)
    labels_after, hulls_after, _ = prepare_labels_stack_for_tracking(saved)
    for t in range(3):
        assert list(labels_after[t][0]) == list(labels_before[t][0])
        for before, after in zip(hulls_before[t][0], hulls_after[t][0]):
            np.testing.assert_array_equal(after, before)
