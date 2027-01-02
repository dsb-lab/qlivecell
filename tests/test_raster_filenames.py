from pathlib import Path
import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack import celltrack
from qlivecell.celltrack.core.tools.save_tools import save_metadata, substitute_labels


@pytest.mark.parametrize("name_format,start,total", [
    ("{}", 0, 4), ("{:04d}", 0, 4), ("experiment_t{:04d}", 10, 3),
    ("well7_t{}_ch2", 10, 4), ("{:04d}", 100, 4), ("{}_slice", 1037, 4), (None, 0, 4),
])
def test_source_names_do_not_change_tracked_rasters(tmp_path, name_format, start, total):
    tracked = np.zeros((total, 1, 10, 21), dtype=np.uint16)
    for t in range(len(tracked)):
        tracked[t, :, 2:5, 2 + t:5 + t] = 1
        tracked[t, :, 5:8, 12 + t:15 + t] = 2
    images = (4 + 40 * tracked).astype(np.uint16)
    segmented = tracked.copy()
    for t in range(1, total, 2):
        segmented[t][tracked[t] == 1] = 2
        segmented[t][tracked[t] == 2] = 1
    source_indices = list(range(start, start + len(tracked)))
    args = {"batch_size": 3, "batch_overlap": 1}
    if name_format is None:
        source = tmp_path / "movie.tif"
        tifffile.imwrite(source, images, photometric="minisblack", metadata={"axes": "TZYX"})
        inputs = [source]
    else:
        source = tmp_path / "images"
        source.mkdir()
        args["name_format"] = name_format
        inputs = [source / f"{name_format.format(i)}.tif" for i in source_indices]
        for path, frame in reversed(list(zip(inputs, images))):
            tifffile.imwrite(path, frame, photometric="minisblack", metadata={"axes": "ZYX"})
    original_bytes = [file.read_bytes() for file in inputs]
    frames_seen = []

    def evaluate(frame, **kwargs):
        t = len(frames_seen)
        np.testing.assert_array_equal(frame[:, 0], images[t])
        frames_seen.append(t)
        return (segmented[t],)

    results = tmp_path / "results"
    tracker = cellSegTrack(str(source), str(results), batch_args=args,
                           tracking_args={"method": "hungarian", "distance_units": "px"},
                           segmentation_args={"method": "cellpose3D",
                                              "model": SimpleNamespace(eval=evaluate)})
    assert list(tracker.source_indices) == source_indices
    assert tracker.image_files == (None if name_format is None else [str(p) for p in inputs])
    paths = [results / f"{index}.npy" for index in source_indices]
    with patch.object(os, "listdir", wraps=os.listdir) as listings, \
            patch.object(os, "scandir", wraps=os.scandir) as scans:
        tracker.segment()
        assert frames_seen == list(range(len(tracked)))
        np.testing.assert_array_equal([np.load(path) for path in paths], segmented)
        with patch.object(celltrack, "substitute_labels", wraps=celltrack.substitute_labels) as substitute:
            tracker.track()
        changes = substitute.call_args.args[3]
        results = Path(tracker.path_to_save)
        paths = [results / path.name for path in paths]
        expected_changes = [[[0, 1], [1, 0]] if t % 2 else [] for t in range(total)]
        assert [sorted(table.tolist()) for table in changes] == expected_changes
        np.testing.assert_array_equal([np.load(path) for path in paths], tracked)

        tracker.load(restore_metadata=False, batch_args={"batch_size": 3, "batch_overlap": 2})
        next_times = list(range(1, total))
        for batch, times in ((1, next_times), (0, [0, 1, 2]), (1, next_times)):
            tracker.set_batch(batch_number=batch, plotting=False)
            assert tracker.batch_times_list_global == times
            local_times = list(range(len(times)))
            assert sorted((cell.label, list(cell.times)) for cell in tracker.jitcells) == [
                (0, local_times), (1, local_times),
            ]
            for cell in tracker.jitcells:
                for t, masks in enumerate(cell.masks):
                    y, x = np.where(tracked[times[t], 0] == cell.label + 1)
                    np.testing.assert_array_equal(masks[0], np.column_stack((x, y)))
        for listing in (listings, scans):
            assert all(str(call.args[0]).rstrip("/") != str(results)
                       for call in listing.call_args_list if call.args)
    assert set(results.glob("*.npy")) == set(paths)
    np.testing.assert_array_equal([np.load(path) for path in paths], tracked)
    assert [file.read_bytes() for file in inputs] == original_bytes
    reopened = cellSegTrack(str(source), str(results), batch_args=args)
    reopened.load()
    assert sorted((cell.label, list(cell.times)) for cell in reopened.jitcells) == [
        (0, [0, 1, 2]), (1, [0, 1, 2]),
    ]


@pytest.mark.parametrize("directory", [False, True])
@pytest.mark.parametrize("missing", [None, 1, 3])
def test_complete_raster_operations_use_only_expected_source_indices(tmp_path, missing, directory):
    source = tmp_path / "movie.tif"
    frames = np.zeros((4, 1, 8, 12), dtype=np.uint16)
    frames[:, :, 2:5, 2:5] = 1
    frames[:, :, 2:5, 7:10] = 2
    if missing == 3:
        frames[1, :, 2:5, 2:5] = 2
        frames[1, :, 2:5, 7:10] = 1
    source_indices = list(range(10, 14)) if directory else list(range(4))
    if directory:
        source = tmp_path / "images"
        source.mkdir()
        for index, frame in zip(source_indices, frames):
            tifffile.imwrite(source / f"{index:04d}.tif", frame, photometric="minisblack",
                             metadata={"axes": "ZYX"})
    else:
        tifffile.imwrite(source, frames, photometric="minisblack", metadata={"axes": "TZYX"})
    results = tmp_path / "results"
    tracker = cellSegTrack(str(source), str(results), batch_args={"batch_size": 3},
                           tracking_args={"distance_th": 7.5, "distance_th_units": "px"})
    for t, frame in enumerate(frames):
        if t != missing:
            np.save(results / f"{source_indices[t]}.npy", frame)
    if directory:
        for t in range(len(frames)):
            (results / f"{t}.npy").write_bytes(b"not a raster for this source index")
    for name in ("notes.txt", "preview.tif", "0001.npy", "experiment_t0003.npy", "20.npy"):
        (results / name).write_bytes(b"not a raster for this movie")
    (results / "cache.npy").mkdir()
    save_metadata(tracker.metadata, tracker.path_to_save)
    saved = {file: file.read_bytes() for file in results.iterdir() if file.is_file()}

    for action in (tracker.track, lambda: tracker.load(restore_metadata=False)):
        if missing is None:
            action()
        else:
            with pytest.raises(FileNotFoundError) as error:
                action()
            assert error.value.filename == str(results / f"{source_indices[missing]}.npy")
        assert {file: file.read_bytes() for file in saved} == saved
    assert {file for file in results.iterdir() if file.suffix == ".npy" and file.is_file()} == {
        file for file in saved if file.suffix == ".npy"
    }


def test_deferred_substitution_requires_only_affected_rasters(tmp_path):
    path = tmp_path / "101.npy"
    np.save(path, np.array([[[0, 1, 2]]], dtype=np.uint16))
    source_indices = [10, 22, 101]
    changes = [[], [[0, 1]], [[0, 1], [1, 0]]]
    saved = path.read_bytes()
    with pytest.raises(FileNotFoundError) as error:
        substitute_labels(0, 3, str(tmp_path) + "/", changes, source_indices)
    assert error.value.filename == str(tmp_path / "22.npy")
    assert path.read_bytes() == saved
    changes[1] = []
    substitute_labels(0, 3, str(tmp_path) + "/", changes, source_indices)
    np.testing.assert_array_equal(np.load(path), [[[0, 2, 1]]])
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("times,batch_size,overlap", [(4, 1, 0), (1, 2, 1)])
def test_reopening_raises_before_saving_when_the_last_raster_is_missing(
    tmp_path, times, batch_size, overlap,
):
    source = tmp_path / "movie.tif"
    frames = np.zeros((times, 1, 8, 12), dtype=np.uint16)
    tifffile.imwrite(source, frames, photometric="minisblack", metadata={"axes": "TZYX"})
    results = tmp_path / "results"
    tracker = cellSegTrack(str(source), str(results),
                           batch_args={"batch_size": batch_size, "batch_overlap": overlap})
    save_metadata(tracker.metadata, str(results))
    for t, frame in enumerate(frames[:-1]):
        np.save(results / f"{t}.npy", frame)
    saved = {path: path.read_bytes() for path in results.iterdir() if path.is_file()}

    with patch.object(np, "save", side_effect=AssertionError("wrote a raster")):
        with pytest.raises(FileNotFoundError) as error:
            tracker.load()
    assert error.value.filename == str(results / f"{times - 1}.npy")
    assert {path: path.read_bytes() for path in results.iterdir() if path.is_file()} == saved


def test_single_frame_batches_open_and_reach_final_observation(tmp_path):
    source = tmp_path / "movie.tif"
    frames = np.zeros((4, 1, 8, 12), dtype=np.uint16)
    for t, frame in enumerate(frames):
        frame[:, 2:5, 2 + t:5 + t] = 1
    tifffile.imwrite(source, frames, photometric="minisblack", metadata={"axes": "TZYX"})
    results = tmp_path / "results"
    tracker = cellSegTrack(str(source), str(results),
                           batch_args={"batch_size": 1, "batch_overlap": 0})
    save_metadata(tracker.metadata, str(results))
    for t, frame in enumerate(frames):
        np.save(results / f"{t}.npy", frame)

    tracker.load()
    assert tracker.batch_all_rounds_times == [[0], [1], [2], [3]]
    for t in (1, 2, 3, 3):
        tracker.set_batch(batch_change=1, plotting=False)
        assert tracker.batch_times_list_global == [t]
        np.testing.assert_array_equal(tracker.hyperstack[0, :, 0], frames[t])
        cell, = tracker.jitcells
        assert list(cell.times) == [0]
        y, x = np.where(frames[t, 0])
        np.testing.assert_array_equal(cell.masks[0][0], np.column_stack((x, y)))

    tracker.update_labels(backup=False)
    np.testing.assert_array_equal([np.load(results / f"{t}.npy") for t in range(4)], frames)



@pytest.mark.parametrize("size,overlap,error,match", [
    (3, -1, ValueError, "batch_overlap must be nonnegative"),
    (0, 0, ValueError, "batch_size must be at least 1"),
    (-1, -2, ValueError, "batch_size must be at least 1"),
    (3, 3, ValueError, "batch size has to be bigger"),
    (3, 4, ValueError, "batch size has to be bigger"),
    (True, 0, TypeError, "batch_size must be an integer"),
    (np.bool_(True), 0, TypeError, "batch_size must be an integer"),
    (3, True, TypeError, "batch_overlap must be an integer"),
    (3, np.bool_(False), TypeError, "batch_overlap must be an integer"),
    (3.0, 1, TypeError, "batch_size must be an integer"),
    (np.float32(3.5), 1, TypeError, "batch_size must be an integer"),
    (3, 1.0, TypeError, "batch_overlap must be an integer"),
    (3, np.float64(0.5), TypeError, "batch_overlap must be an integer"),
    ("3", 1, TypeError, "batch_size must be an integer"),
    (3, None, TypeError, "batch_overlap must be an integer"),
    (np.array(3), 1, TypeError, "batch_size must be an integer"),
    (3, np.timedelta64(1, "ns"), TypeError, "batch_overlap must be an integer"),
])
def test_invalid_batch_sizes_and_overlaps_are_rejected(tmp_path, size, overlap, error, match):
    source = tmp_path / "movie.tif"
    frames = np.ones((7, 1, 8, 12), dtype=np.uint16)
    tifffile.imwrite(source, frames, photometric="minisblack", metadata={"axes": "TZYX"})
    results = tmp_path / "results"
    tracker = cellSegTrack(str(source), str(results))
    save_metadata(tracker.metadata, str(results))
    for t, frame in enumerate(frames):
        np.save(results / f"{t}.npy", frame)
    saved = {path: path.read_bytes() for path in results.rglob("*") if path.is_file()}

    invalid = {"batch_size": size, "batch_overlap": overlap}
    with pytest.raises(error, match=match):
        cellSegTrack(str(source), str(results), batch_args=invalid)
    with patch.object(tracker, "init_batch", side_effect=AssertionError("opened invalid batch")):
        with pytest.raises(error, match=match):
            tracker.load(batch_args=invalid)
    assert {path: path.read_bytes() for path in results.rglob("*") if path.is_file()} == saved


@pytest.mark.parametrize("batch_args,expected", [
    ({}, [[0, 1, 2, 3, 4], [4, 5, 6]]),
    ({"batch_size": 1, "batch_overlap": 0}, [[0], [1], [2], [3], [4], [5], [6]]),
    ({"batch_size": 3, "batch_overlap": 0}, [[0, 1, 2], [3, 4, 5], [6]]),
    ({"batch_size": 3, "batch_overlap": 1}, [[0, 1, 2], [2, 3, 4], [4, 5, 6], [6]]),
    ({"batch_size": np.uint64(3), "batch_overlap": np.int64(1)},
     [[0, 1, 2], [2, 3, 4], [4, 5, 6], [6]]),
    ({"batch_size": np.int64(3), "batch_overlap": np.uint64(2)},
     [[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 6], [5, 6]]),
])
def test_valid_batch_sizes_and_overlaps_keep_the_schedule(tmp_path, batch_args, expected):
    source = tmp_path / "movie.tif"
    frames = np.ones((7, 1, 8, 12), dtype=np.uint16)
    tifffile.imwrite(source, frames, photometric="minisblack", metadata={"axes": "TZYX"})
    results = tmp_path / "results"
    tracker = cellSegTrack(str(source), str(results), batch_args=batch_args)
    assert type(tracker._batch_args["batch_size"]) is int
    assert type(tracker._batch_args["batch_overlap"]) is int
    save_metadata(tracker.metadata, str(results))
    for t, frame in enumerate(frames):
        np.save(results / f"{t}.npy", frame)

    tracker.load(batch_args=batch_args)
    assert type(tracker.batch_size) is int
    assert type(tracker.batch_overlap) is int
    assert tracker.batch_rounds == len(expected)
    assert tracker.batch_all_rounds_times == expected
    assert sorted({t for batch in tracker.batch_all_rounds_times for t in batch}) == list(range(7))
    tracker.set_batch(batch_number=len(expected) - 1, plotting=False)
    assert tracker.batch_times_list_global == expected[-1]


def test_obsolete_save_format_is_rejected(tmp_path):
    source = tmp_path / "movie.tif"
    tifffile.imwrite(source, np.zeros((4, 5), dtype=np.uint16), photometric="minisblack")
    with pytest.raises(ValueError, match="Unknown batch argument 'name_format_save'"):
        cellSegTrack(str(source), str(tmp_path / "results"), batch_args={"name_format_save": "{}"})
