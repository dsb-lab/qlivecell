from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack import celltrack
from qlivecell.celltrack.core.dataclasses import MAX_CELL_LABEL
from qlivecell.celltrack.core.tools.save_tools import save_metadata
from qlivecell.celltrack.core.tracking.tracking import (
    fill_tracking_args,
    greedy_tracking,
    hungarian_tracking,
)


@pytest.mark.parametrize("method", ["greedy", "hungarian"])
@pytest.mark.parametrize("labels, expected, changes", [
    pytest.param([[4, 8], [9, 3]], [[4, 8], [4, 8]],
                 [[[4, 4], [8, 8]], [[9, 4], [3, 8]]], id="populated-to-populated"),
    pytest.param([[4, 8], []], [[4, 8], []],
                 [[[4, 4], [8, 8]], []], id="populated-to-empty"),
    pytest.param([[], [9, 3]], [[], [21, 22]],
                 [[], [[9, 21], [3, 22]]], id="empty-to-populated"),
    pytest.param([[], []], [[], []], [[], []], id="empty-to-empty"),
])
def test_tracking_adjacent_observations(method, labels, expected, changes):
    positions = [[0, 3, 2], [0, 11, 2]]
    centers = [positions[:len(frame)] for frame in labels]

    if method == "greedy":
        final_labels, correspondance = greedy_tracking(labels, centers, (1., 1.), 4., 0., lab_max=20)
    else:
        outlines = [np.array([[[x, y], [x + 1, y], [x, y + 1]] for _, x, y in frame])
                    for frame in centers]
        args = fill_tracking_args({"method": "hungarian"})
        final_labels, correspondance = hungarian_tracking(
            labels, centers, outlines, outlines, (1., 1.), 0., args, lab_max=20
        )

    assert final_labels == expected
    assert correspondance == changes


@pytest.mark.parametrize("method", ["greedy", "hungarian"])
@pytest.mark.parametrize("local_labels, tracked_labels", [
    pytest.param([(3, 6), (6, 3)], [(3, 6), (3, 6)], id="label-swap"),
    pytest.param([(3, 6), (0, 0)], [(3, 6), (0, 0)], id="empty-final"),
    pytest.param([(0, 0), (6, 3), (3, 6)], [(0, 0), (3, 2), (3, 2)], id="empty-first"),
    pytest.param([(3, 6), (0, 0), (3, 6), (6, 3)],
                 [(3, 6), (0, 0), (7, 8), (7, 8)], id="empty-middle"),
    pytest.param([(3, 6), (0, 0), (0, 0), (6, 3), (0, 0), (3, 6)],
                 [(3, 6), (0, 0), (0, 0), (8, 7), (0, 0), (9, 10)], id="several-gaps"),
    pytest.param([(0, 0), (0, 0), (0, 0)], [(0, 0), (0, 0), (0, 0)], id="entirely-empty"),
])
def test_tracking_and_reopening_saved_observations(tmp_path, method, local_labels, tracked_labels):
    # The pairs are stored raster values for the left and right objects.
    regions = np.zeros((len(local_labels), 2, 8, 15), dtype=np.uint8)
    for t, frame in enumerate(regions):
        x = t % 2
        frame[:, 1:4, 1 + x:4 + x] = 1
        frame[0, 2, 2 + x] = 0
        frame[0, 5:7, 10 + x:13 + x] = 2

    segmented = np.array([np.array([0, *labels], dtype=np.uint16)[frame]
                          for labels, frame in zip(local_labels, regions)])
    expected = np.array([np.array([0, *labels], dtype=np.uint16)[frame]
                         for labels, frame in zip(tracked_labels, regions)])
    images = np.where(segmented, 20 + 20 * regions, 5).astype(np.uint16)

    source = tmp_path / "images"
    source.mkdir()
    indices = list(range(10, 10 + len(segmented)))
    inputs = [source / f"frame{i:04d}.tif" for i in indices]
    for path, frame in reversed(list(zip(inputs, images))):
        tifffile.imwrite(path, frame, photometric="minisblack", metadata={"axes": "ZYX"})
    original_bytes = [path.read_bytes() for path in inputs]

    results = tmp_path / "results"
    batch_args = {"name_format": "frame{:04d}", "batch_size": len(segmented), "batch_overlap": 0}
    args = {"method": method, "z_th": 0, "z_th_units": "planes"}
    if method == "greedy":
        args.update(distance_th=4, distance_th_units="px")
    else:
        args["distance_units"] = "px"
    tracker = cellSegTrack(str(source), str(results), batch_args=batch_args, tracking_args=args)
    paths = [results / f"{index}.npy" for index in indices]
    for path, frame in zip(paths, segmented):
        np.save(path, frame)
    save_metadata(tracker.metadata, tracker.path_to_save)

    with patch.object(celltrack, "substitute_labels", wraps=celltrack.substitute_labels) as substitute:
        tracker.track()

    changes = substitute.call_args.args[3]
    results = Path(tracker.path_to_save)
    paths = [results / path.name for path in paths]
    # The correspondence uses logical labels, one below the positive raster values.
    expected_changes = []
    for local, tracked in zip(local_labels, tracked_labels):
        expected_changes.append({a - 1: b - 1 for a, b in zip(local, tracked) if a != b})
    assert [dict(table.tolist()) for table in changes] == expected_changes
    assert all(len(table) == len(rows) for table, rows in zip(changes, expected_changes))
    np.testing.assert_array_equal([np.load(path) for path in paths], expected)
    np.testing.assert_array_equal(expected > 0, segmented > 0)

    reopened = cellSegTrack(str(source), str(results), batch_args=batch_args)
    reopened.load()
    assert reopened._seg_args["model"] is None
    assert not reopened.apoptotic_events and not reopened.mitotic_events
    np.testing.assert_array_equal(reopened.hyperstack[:, :, 0], images)

    seen = set()
    for cell in reopened.jitcells:
        x, y = cell.masks[0][0][0]
        value = expected[cell.times[0], cell.zs[0][0], y, x]
        assert value > 0 and value not in seen
        seen.add(value)
        occupied = expected == value
        assert list(cell.times) == np.flatnonzero(occupied.any(axis=(1, 2, 3))).tolist()
        for tid, t in enumerate(cell.times):
            assert list(cell.zs[tid]) == np.flatnonzero(occupied[t].any(axis=(1, 2))).tolist()
            for zid, z in enumerate(cell.zs[tid]):
                np.testing.assert_array_equal(cell.masks[tid][zid][:, ::-1],
                                              np.argwhere(occupied[t, z]))

    assert seen == set(np.unique(expected)) - {0}
    assert [path.read_bytes() for path in inputs] == original_bytes


@pytest.mark.parametrize("method", ["greedy", "hungarian"])
@pytest.mark.parametrize("exhausted", [False, True], ids=["last-available-label", "exhausted"])
def test_tracking_label_capacity_after_empty_observation(tmp_path, method, exhausted):
    segmented = np.zeros((4, 1, 8, 15), dtype=np.uint16)
    segmented[0, 0, 2:5, 2:5] = MAX_CELL_LABEL
    segmented[1, 0, 2:5, 2:5] = segmented[3, 0, 2:5, 2:5] = 2
    if exhausted:
        segmented[3, 0, 2:5, 10:13] = 3

    source = tmp_path / "movie.tif"
    images = np.where(segmented > 0, 100, 5).astype(np.uint16)
    tifffile.imwrite(source, images, photometric="minisblack", metadata={"axes": "TZYX"})
    original = source.read_bytes()
    results = tmp_path / "results"
    args = {"method": method}
    if method == "greedy":
        args["distance_th_units"] = "px"
    else:
        args["distance_units"] = "px"
    tracker = cellSegTrack(str(source), str(results), tracking_args=args)
    paths = [results / f"{t}.npy" for t in range(len(segmented))]
    for path, frame in zip(paths, segmented):
        np.save(path, frame)
    save_metadata(tracker.metadata, tracker.path_to_save)
    before = [path.read_bytes() for path in [*paths, results / "metadata.json"]]

    if exhausted:
        with pytest.raises(OverflowError, match=r"^Maximum cell label capacity exceeded\.$"):
            tracker.track()
        assert [path.read_bytes() for path in [*paths, results / "metadata.json"]] == before
    else:
        tracker.track()
        paths = [Path(tracker.path_to_save) / path.name for path in paths]
        expected = segmented.copy()
        expected[1, 0, 2:5, 2:5] = MAX_CELL_LABEL
        expected[3, 0, 2:5, 2:5] = MAX_CELL_LABEL + 1
        np.testing.assert_array_equal([np.load(path) for path in paths], expected)

    assert source.read_bytes() == original
