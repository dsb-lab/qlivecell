from pathlib import Path
import json
import shutil
from types import SimpleNamespace
from unittest.mock import patch

from numba.typed import List
import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack import celltrack
from qlivecell.celltrack.core.tools.save_tools import save_metadata


def write_source(path, images, names=None, axes=True):
    if names is None:
        tifffile.imwrite(path, images, photometric="minisblack",
                         metadata={"axes": "TZCYX"} if axes else {})
        return [path]
    path.mkdir()
    files = [path / name for name in names]
    for file, frame in reversed(list(zip(files, images))):
        tifffile.imwrite(file, frame, photometric="minisblack",
                         metadata={"axes": "ZCYX"} if axes else {})
    return files


@pytest.mark.parametrize("directory", [False, True])
def test_source_association_survives_relocation_and_rebatching(tmp_path, directory):
    masks = np.zeros((5, 2, 8, 24), dtype=np.uint16)
    for t in range(5):
        masks[t, :, 1:4, 2 + t:5 + t] = 1
        masks[t, :, 4:7, 9 + t:12 + t] = 2
        masks[t, :, 1:4, 16 + t:19 + t] = 3
    images = np.empty((5, 2, 2, 8, 24), dtype=np.uint16)
    images[:, :, 0] = 257 * (10 + 20 * masks)
    images[:, :, 1] = 257 * (20 + 20 * masks)
    names = [f"frame{i:04d}.tif" for i in range(10, 15)] if directory else None
    source = tmp_path / ("images" if directory else "movie.tif")
    files = write_source(source, images, names)
    original_bytes = [file.read_bytes() for file in files]
    seen = []

    def evaluate(frame, **kwargs):
        t = len(seen)
        seen.append(t)
        np.testing.assert_array_equal(frame, images[t] // 257)
        return (masks[t],)

    results = tmp_path / "results"
    manual = {"voxel_size_um": [1.5, .30, .20], "elapsed_times_s": [4, 34, 69, 99, 132]}
    tracker = cellSegTrack(str(source), str(results), analysis_channel=1, calibration=manual,
                           segmentation_args={"method": "cellpose3D", "input_channels": [0, 1],
                                              "model": SimpleNamespace(eval=evaluate)},
                           tracking_args={"distance_th": 7.5, "distance_th_units": "px",
                                          "z_th": 2, "z_th_units": "planes"},
                           batch_args={"name_format": "frame{:04d}", "dtype": "uint8",
                                       "batch_size": 3, "batch_overlap": 1})
    tracker.segment()
    assert seen == list(range(5))
    metadata = json.loads((results / "metadata.json").read_text())
    expected_source = {
        "files": [file.name for file in files],
        "source_indices": list(range(10, 15)) if directory else None,
        "axes": ["ZCYX" if directory else "TZCYX"],
        "native_dtypes": ["uint16"], "channels": 2, "analysis_channel": 1,
        "rescale": {"dtype": "uint8", "bounds": [0, 65535]},
    }
    assert metadata["source"] == expected_source
    tracker.track()
    results = Path(tracker.path_to_save)
    tracker.load(restore_metadata=False)
    tracker.apoptotic_events.append(List([2, 4]))
    tracker.mitotic_events.append(List([List([0, 1]), List([1, 2]), List([2, 2])]))
    tracker.blocked_cells.append(1)
    tracker.update_labels(backup=False)

    elsewhere = tmp_path / "moved"
    elsewhere.mkdir()
    relocated = elsewhere / source.name
    if directory:
        shutil.copytree(source, relocated)
    else:
        shutil.copyfile(source, relocated)
    reopened = cellSegTrack(str(relocated), str(results),
                            batch_args={"name_format": "frame{}", "dtype": "uint8",
                                        "intensity_range": (0, 65535)})
    reopened.load(batch_args={"batch_size": 3, "batch_overlap": 2})
    assert reopened.calibration == {"voxel_size_um": [1.5, .30, .20],
                                   "time_interval_s": None, "elapsed_times_s": [0, 30, 65, 95, 128]}
    assert reopened.metadata.manual_calibration == {
        "voxel_size_um": [1.5, .30, .20], "elapsed_times_s": [0, 30, 65, 95, 128],
    }
    assert [list(event) for event in reopened.apoptotic_events] == [[2, 4]]
    assert [[list(role) for role in event] for event in reopened.mitotic_events] == [
        [[0, 1], [1, 2], [2, 2]],
    ]
    assert list(reopened.blocked_cells) == [1]
    for batch, times in enumerate(reopened.batch_all_rounds_times):
        reopened.set_batch(batch_number=batch, plotting=False)
        np.testing.assert_array_equal(reopened.hyperstack, images[times] // 257)
        for cell in reopened.jitcells:
            assert list(cell.times) == list(range(len(times)))
            for i, t in enumerate(times):
                y, x = np.where(masks[t, 0] == cell.label + 1)
                np.testing.assert_array_equal(cell.masks[i][0], np.column_stack((x, y)))
    assert json.loads((results / "metadata.json").read_text())["source"] == expected_source
    indices = range(10, 15) if directory else range(5)
    paths = [results / f"{index}.npy" for index in indices]
    assert set(results.glob("*.npy")) == set(paths)
    np.testing.assert_array_equal([np.load(path) for path in paths], masks)
    assert [file.read_bytes() for file in files] == original_bytes
    assert [(elsewhere / source.name / file.name if directory else relocated).read_bytes()
            for file in files] == original_bytes


@pytest.mark.parametrize("directory,change,message", [
    (False, "names", "files"), (True, "names", "files"),
    (True, "indices", "source_indices"), (True, "order", "files"),
    (False, "times", "image dimensions"), (True, "times", "image dimensions"),
    (False, "axes", "axes"), (True, "axes", "axes"),
    (True, "native dtype", "native_dtypes"), (False, "channels", "channels"),
    (False, "dtype", "rescale"), (True, "bounds", "rescale"),
    (False, "analysis channel", "analysis_channel"),
])
def test_incompatible_source_is_rejected_before_result_access(tmp_path, directory, change, message):
    original = tmp_path / "original"
    other = tmp_path / "other"
    original.mkdir()
    other.mkdir()
    filename = "movie.tif"
    source = original / ("images" if directory else filename)
    second = other / ("images" if directory else filename)
    frames = np.arange(4 * 2 * 2 * 8 * 12, dtype=np.uint16).reshape(4, 2, 2, 8, 12) + 10
    names = [f"12{i}.tif" for i in range(10, 14)] if directory else None
    files = write_source(source, frames, names, axes=change != "axes")
    args = {"name_format": "12{}", "dtype": "uint8", "intensity_range": (0, 4095)}
    if change == "axes":
        args["axes"] = "ZCYX" if directory else "TZCYX"
    results = tmp_path / "results"
    tracker = cellSegTrack(str(source), str(results), batch_args=args, analysis_channel=0)
    save_metadata(tracker.metadata, tracker.path_to_save)
    raster = np.zeros((2, 8, 12), dtype=np.uint16)
    raster[:, 2:5, 3:6] = 1
    for index in (range(10, 14) if directory else range(4)):
        np.save(results / f"{index}.npy", raster)
    saved = {file: file.read_bytes() for file in results.iterdir() if file.is_file()}
    source_bytes = [file.read_bytes() for file in files]

    if change == "names":
        if directory:
            names = [f"other{i}.tif" for i in range(10, 14)]
            args["name_format"] = "other{}"
        else:
            second = second.with_name("other.tif")
    elif change == "indices":
        args["name_format"] = "{}"
    elif change == "times":
        frames = frames[:-1]
        if directory:
            names = names[:-1]
    elif change == "axes":
        args["axes"] = "CZYX" if directory else "TCZYX"
    elif change == "channels":
        frames = frames[:, :, :1]
    elif change == "dtype":
        args["dtype"] = "uint16"
    elif change == "bounds":
        args["intensity_range"] = (0, 8191)

    replacement = write_source(second, frames + 1, names, axes=change != "axes")
    if change == "native dtype":
        tifffile.imwrite(replacement[-1], frames[-1].astype(np.uint32) + 1,
                         photometric="minisblack", metadata={"axes": "ZCYX"})
    analysis_channel = 1 if change == "analysis channel" else 0
    with patch.object(celltrack, "resolve_image_files", wraps=celltrack.resolve_image_files) as resolve:
        if change == "order":
            ordered, indices = celltrack.resolve_image_files(str(second), args["name_format"])
            resolve.return_value = (ordered[::-1], indices[::-1])
        with patch.object(np, "load", side_effect=AssertionError("read a raster")), \
                patch.object(np, "save", side_effect=AssertionError("wrote a raster")), \
                patch.object(celltrack, "save_metadata", side_effect=AssertionError("wrote metadata")):
            with pytest.raises(ValueError, match=message):
                cellSegTrack(str(second), str(results), analysis_channel=analysis_channel, batch_args=args)
    assert {file: file.read_bytes() for file in saved} == saved
    assert [file.read_bytes() for file in files] == source_bytes


@pytest.mark.parametrize("metadata_exists", [False, True])
def test_reopening_cannot_assign_source_to_old_results(tmp_path, metadata_exists):
    source = tmp_path / "movie.tif"
    write_source(source, np.ones((3, 1, 1, 5, 6), dtype=np.uint16))
    results = tmp_path / "results"
    tracker = cellSegTrack(str(source), str(results))
    if metadata_exists:
        save_metadata(tracker.metadata, tracker.path_to_save)
        path = results / "metadata.json"
        metadata = json.loads(path.read_text())
        del metadata["source"]
        path.write_text(json.dumps(metadata))
    np.save(results / "0.npy", np.zeros((1, 5, 6), dtype=np.uint16))
    saved = {file: file.read_bytes() for file in results.iterdir() if file.is_file()}
    for restore_metadata in (True, False):
        error = ValueError if metadata_exists else FileNotFoundError
        message = "no source association" if metadata_exists else "metadata.json"
        with patch.object(np, "load", side_effect=AssertionError("read a raster")), \
                patch.object(np, "save", side_effect=AssertionError("wrote a raster")), \
                patch.object(celltrack, "save_metadata", side_effect=AssertionError("wrote metadata")):
            with pytest.raises(error, match=message):
                tracker.load(restore_metadata=restore_metadata)
    assert {file: file.read_bytes() for file in results.iterdir() if file.is_file()} == saved


def test_reopening_accepts_equivalent_native_dtype_and_axis_settings(tmp_path):
    source = tmp_path / "movie.tif"
    images = np.arange(90, dtype=np.uint16).reshape(3, 1, 1, 5, 6)
    write_source(source, images)
    results = tmp_path / "results"
    tracker = cellSegTrack(str(source), str(results))
    for t in range(3):
        np.save(results / f"{t}.npy", np.zeros((1, 5, 6), dtype=np.uint16))
    save_metadata(tracker.metadata, tracker.path_to_save)
    for bounds in (None, (0, 65535)):
        reopened = cellSegTrack(str(source), str(results),
                                batch_args={"axes": "TZCYX", "dtype": "uint16",
                                            "intensity_range": bounds})
        reopened.load()
        np.testing.assert_array_equal(reopened.hyperstack, images)
