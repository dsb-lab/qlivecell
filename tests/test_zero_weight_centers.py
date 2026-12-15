import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.tools.save_tools import save_metadata
from qlivecell.celltrack.core.dataclasses import construct_jitCell_from_Cell
from qlivecell.celltrack.core.segmentation.segmentation_tools import (
    assign_labels,
    extract_cell_centers,
)
from qlivecell.celltrack.core.tools.cell_tools import (
    create_cell,
    outline_from_mask_nb,
    update_jitcell,
)
from qlivecell.celltrack.core.tracking.tracking_tools import (
    get_labels_centers,
    prepare_labels_stack_for_tracking,
)


CONNECTED = [[1, 1], [2, 1], [2, 2]]
DISCONNECTED = [[1, 1], [5, 3]]


@pytest.mark.parametrize("path", ["construction", "jit_cache", "segmentation"])
@pytest.mark.parametrize(
    "points, intensities, expected",
    [
        pytest.param(CONNECTED, [2, 3, 7], [11 / 6, 19 / 12], id="connected-positive"),
        pytest.param(DISCONNECTED, [1, 15], [4.75, 2.875], id="disconnected-positive"),
        pytest.param(DISCONNECTED, [1, 1], [3, 2], id="center-in-gap"),
        pytest.param(CONNECTED, [0, 0, 0], [5 / 3, 4 / 3], id="connected-zero"),
        pytest.param(DISCONNECTED, [0, 0], [3, 2], id="disconnected-zero"),
        pytest.param([[5, 3]], [0], [5, 3], id="singleton-zero"),
        pytest.param(DISCONNECTED, [2, -2], [3, 2], id="canceling-intensities"),
        pytest.param(
            [[1, 1], [2, 1], [3, 1], [4, 1]],
            [100_000_000, -1, -100_000_000, 1],
            [2.5, 1],
            id="float32-cancellation",
        ),
    ],
)
def test_plane_center(path, points, intensities, expected):
    mask = np.array(points, dtype=np.uint16)
    outline = outline_from_mask_nb(mask).copy()
    stacks = np.zeros((1, 1, 6, 8), dtype=np.float32)
    stacks[0, 0, mask[:, 1], mask[:, 0]] = intensities

    if path == "segmentation":
        rows, cols = extract_cell_centers(stacks[0], [[outline]], [[mask]])
        center = [cols[0][0], rows[0][0]]
    else:
        if path == "construction":
            cell = create_cell(0, [[0]], [0], [[outline]], [[mask]], stacks)
        else:
            cell = construct_jitCell_from_Cell(
                create_cell(0, [[0]], [0], [[outline]], [[mask]])
            )
            update_jitcell(cell, stacks, "weighted_centroid")
        center = cell.centers[0][1:]
        np.testing.assert_allclose(cell.centers_all[0][0], [0, *expected])
        np.testing.assert_allclose([cell.centersj[0][0], cell.centersi[0][0]], expected)
        assert cell.centers_weight[0] == cell.centers_all_weight[0][0] == sum(intensities)
        np.testing.assert_array_equal(cell.masks[0][0], points)

    assert np.isfinite(center).all()
    np.testing.assert_allclose(center, expected)
    np.testing.assert_array_equal(mask, points)


@pytest.fixture
def multiplane():
    masks = [
        np.array(points, dtype=np.uint16)
        for points in ([[4, 3]], [[2, 3], [6, 3]], [[3, 3], [4, 3], [5, 3]])
    ]
    stacks = np.zeros((2, 3, 7, 9), dtype=np.uint16)
    raster = np.zeros_like(stacks)
    for z, mask in enumerate(masks):
        x, y = mask.T
        raster[:, z, y, x] = 1
        stacks[0, z, y, x] = (0, 6, 4)[z]
    return stacks, raster, masks


def assert_weighted_caches(cell, masks):
    np.testing.assert_array_equal(cell.centers, [[1, 4, 3], [0, 4, 3]])
    np.testing.assert_array_equal(cell.centers_weight, [12, 0])
    np.testing.assert_array_equal(cell.centers_all_weight, [[0, 12, 12], [0, 0, 0]])
    for t in range(2):
        np.testing.assert_array_equal(cell.centers_all[t], [[0, 4, 3], [1, 4, 3], [2, 4, 3]])
        for z, mask in enumerate(masks):
            np.testing.assert_array_equal(cell.masks[t][z], mask)


def test_representative_center_and_geometric_mode(multiplane):
    stacks, _, masks = multiplane
    outlines = [outline_from_mask_nb(mask).copy() for mask in masks]
    cell = create_cell(0, [[0, 1, 2], [0, 1, 2]], [0, 1], [outlines, outlines],
                       [masks, masks], stacks)
    assert_weighted_caches(cell, masks)

    jitcell = construct_jitCell_from_Cell(cell)
    update_jitcell(jitcell, stacks, "weighted_centroid")
    assert_weighted_caches(jitcell, masks)
    update_jitcell(jitcell, stacks, "centroid")
    np.testing.assert_array_equal(jitcell.centers, [[2, 4, 3], [2, 4, 3]])
    np.testing.assert_array_equal(jitcell.centers_weight, [3, 3])
    np.testing.assert_array_equal(jitcell.centers_all_weight, [[1, 2, 3], [1, 2, 3]])


def test_tracking_and_concatenation_preparation(multiplane):
    stacks, raster, masks = multiplane
    labels, outlines, plane_masks = prepare_labels_stack_for_tracking(raster)
    tracked_labels, _, tracked_masks, centers = get_labels_centers(
        stacks, labels, outlines, plane_masks
    )
    assert tracked_labels == [[0], [0]]
    np.testing.assert_array_equal(centers, [[[1, 4, 3]], [[0, 4, 3]]])
    np.testing.assert_array_equal(tracked_masks[0][0], masks[1])
    np.testing.assert_array_equal(tracked_masks[1][0], masks[0])

    for t in range(2):
        labels = assign_labels(stacks[t], outlines[t], plane_masks[t], 3., (1., 1.))
        assert labels == [[0], [0], [0]]
        for z, mask in enumerate(masks):
            np.testing.assert_array_equal(plane_masks[t][z][0], mask)


def test_reload_preserves_dark_observations(tmp_path, multiplane):
    stacks, raster, masks = multiplane
    movie = tmp_path / "movie.tif"
    tifffile.imwrite(movie, stacks, imagej=True, metadata={"axes": "TZYX", "spacing": 1})
    results = tmp_path / "results"
    results.mkdir()
    for t, frame in enumerate(raster):
        np.save(results / f"{t}.npy", frame)

    tracker = cellSegTrack(str(movie), str(results))
    save_metadata(tracker.metadata, tracker.path_to_save)
    tracker.load(restore_metadata=False)
    cell, = tracker.jitcells
    assert_weighted_caches(cell, masks)
    for t, frame in enumerate(raster):
        np.testing.assert_array_equal(np.load(results / f"{t}.npy"), frame)
