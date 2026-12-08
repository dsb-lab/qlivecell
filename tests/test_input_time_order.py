import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.tools.save_tools import read_split_times


def write_frames(directory, names, images):
    directory.mkdir()
    for name, image in reversed(list(zip(names, images))):
        tifffile.imwrite(directory / name, image, photometric="minisblack",
                         metadata={"axes": "ZCYX"})


@pytest.mark.parametrize("names, name_format, source_indices", [
    ([f"{i}.tif" for i in range(11)], "{}", list(range(11))),
    (["1.tif", "2.tif", "3.tif"], "{}", [1, 2, 3]),
    (["10.tif", "11.tif", "12.tif"], "{}", [10, 11, 12]),
    (["0000.tif", "0001.tif", "0002.tif"], "{:04d}", [0, 1, 2]),
    (["t0010.tif", "t11.tif", "t0012.tif"], "t{:04d}", [10, 11, 12]),
    (["raw010.TiF", "raw011.tiff", "raw012.TIFF"], "raw{:03d}", [10, 11, 12]),
    (["0_slice.tif", "1_slice.TIFF", "2_slice.tiff"], "{}_slice", [0, 1, 2]),
    (["10.ome.tif", "11.ome.tiff", "12.OME.TIFF"], "{}", [10, 11, 12]),
    (["well7_t0010_ch2.ome.tif", "well7_t11_ch2.TIFF", "well7_t0012_ch2.OME.tiff"],
     "well7_t{:04d}_ch2", [10, 11, 12]),
    (["raw010.ome.tif", "raw011.ome.tiff", "raw012.ome.ome.TIFF"], "raw{:03d}.ome", [10, 11, 12]),
    (["well7_t10_ch2.tif", "well7_t11_ch2.tiff", "well7_t12_ch2.TIF"],
     "well7_t{}_ch2", [10, 11, 12]),
])
def test_directory_order_matches_source_paths(tmp_path, names, name_format, source_indices):
    source = tmp_path / "input"
    shape = (len(names), 2, 2, 5, 6)
    images = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape) + 300
    write_frames(source, names, images)

    times, channels = [len(names) - 1, 0, len(names) - 1], [1, 0]
    selected = read_split_times(str(source), times, name_format=name_format, channels=channels)
    assert selected.dtype == images.dtype
    np.testing.assert_array_equal(selected, images[times][:, :, channels])

    tracker = cellSegTrack(str(source), str(tmp_path / "results"), analysis_channel=0,
                           batch_args={"name_format": name_format})
    assert tracker.total_times == len(names)
    np.testing.assert_array_equal(tracker.hyperstack, images[:1])
    assert tracker.image_files == [str(source / name) for name in names]
    assert list(tracker.source_indices) == source_indices


def test_directory_suffix_in_path_and_unrelated_entries(tmp_path):
    source = tmp_path / "input.tif.backup"
    names = ["0.tif", "1.TIFF", "2.tiff"]
    images = np.arange(90, dtype=np.uint16).reshape(3, 1, 1, 5, 6)
    write_frames(source, names, images)
    (source / "3.tif").mkdir()
    (source / "3.ome.tif").mkdir()
    (source / "notes.txt").write_text("unrelated")
    (source / "reference.ome.tif").write_bytes(b"unrelated TIFF stem")
    (source / "4.tif.bak").write_bytes(b"unrelated suffix")

    tracker = cellSegTrack(str(source), str(tmp_path / "results"))
    assert tracker.image_files == [str(source / name) for name in names]
    assert list(tracker.source_indices) == [0, 1, 2]
    selected = read_split_times(str(source), [2, 0])
    np.testing.assert_array_equal(selected, images[[2, 0]])


@pytest.mark.parametrize("names, message", [
    (["0.tif", "00.tiff"], "Duplicate TIFF identifier 0"),
    (["0.ome.TIFF", "00.tif"], "Duplicate TIFF identifier 0"),
    (["0.ome.tif", "00.OME.tiff"], "Duplicate TIFF identifier 0"),
    (["10.ome.tif", "12.TIFF"], "Found 10 followed by 12"),
    (["0.tif", "1.tif", "3.tif"], "Found 1 followed by 3"),
    (["10.tif", "20.tiff", "30.TIF"], "Found 10 followed by 20"),
    (["alpha.tif", "beta.tiff"], "no TIFF files match"),
])
def test_invalid_file_sequences_fail_before_decoding(tmp_path, names, message):
    source = tmp_path / "images"
    results = tmp_path / "results"
    images = np.zeros((len(names), 1, 1, 5, 6), dtype=np.uint16)
    write_frames(source, names, images)

    with patch.object(tifffile.TiffFile, "asarray", side_effect=AssertionError("decoded a TIFF")):
        with pytest.raises(ValueError, match=message):
            cellSegTrack(str(source), str(results))
    assert not list(results.glob("*.npy"))


@pytest.mark.parametrize("extension", [".tif", ".tiff", ".TIF", ".TiFf", ".ome.tif", ".OME.TiFf"])
def test_single_tiff_keeps_positions_on_normalized_time_axis(tmp_path, extension):
    movie = tmp_path / ("movie" + extension)
    images = np.arange(720, dtype=np.uint16).reshape(6, 1, 2, 5, 12)
    tifffile.imwrite(movie, images, photometric="minisblack", metadata={"axes": "TZCYX"})
    selected = read_split_times(str(movie), [5, 1, 5], channels=[1])
    np.testing.assert_array_equal(selected, images[[5, 1, 5], :, 1:2])

    tracker = cellSegTrack(str(movie), str(tmp_path / "results"), analysis_channel=0)
    assert tracker.total_times == len(images)
    np.testing.assert_array_equal(tracker.hyperstack, images[:1])
    assert tracker.image_files is None
    assert list(tracker.source_indices) == list(range(len(images)))


@pytest.mark.parametrize("convert", [False, True])
def test_resolved_paths_used_through_tracking_and_reopen(tmp_path, convert):
    source = tmp_path / "input"
    results = tmp_path / "results"
    filenames = [f"t{i:04d}.TiFF" for i in range(10, 15)]
    images = np.empty((5, 2, 2, 8, 12), dtype=np.uint16)
    labels = np.zeros((5, 2, 8, 12), dtype=np.uint16)
    for t in range(5):
        images[t, :, 0] = 4 * (10 + 3 * t)
        images[t, :, 1] = 4 * (20 + 7 * t)
        images[t, :, 0, 2:5, 2 + t:5 + t] = 4 * (150 + t)
        labels[t, :, 2:5, 2 + t:5 + t] = 1
    write_frames(source, filenames, images)

    expected = (images // 4).astype(np.uint8) if convert else images
    scale = 1 if convert else 4
    seen = []

    def evaluate(frame, **kwargs):
        assert frame.dtype == expected.dtype
        np.testing.assert_array_equal(frame, expected[len(seen)])
        seen.append(int(frame[0, 0, 0, 0]))
        return ((frame[:, 0] > 100 * scale).astype(np.uint16),)

    args = {"name_format": "t{:04d}",
            "batch_size": 3, "batch_overlap": 1}
    if convert:
        args.update(dtype="uint8", intensity_range=(0, 1020))
    with patch.object(os, "scandir", wraps=os.scandir) as scans:
        tracker = cellSegTrack(str(source), str(results), analysis_channel=0,
                               segmentation_args={"method": "cellpose3D", "input_channels": [0, 1],
                                                  "model": SimpleNamespace(eval=evaluate)},
                               tracking_args={"distance_th": 7.5, "distance_th_units": "px",
                                              "z_th": 2, "z_th_units": "planes"},
                               batch_args=args)
        tracker.run()
        assert len(seen) == len(expected)
        assert tracker.batch_all_rounds_times == [[0, 1, 2], [2, 3, 4], [4]]
        assert list(tracker.source_indices) == [10, 11, 12, 13, 14]
        assert tracker.image_files == [str(source / name) for name in filenames]
        for index, raster in zip(range(10, 15), labels):
            np.testing.assert_array_equal(np.load(results / f"{index}.npy"), raster)

        tracker.load(batch_args={"batch_size": 4, "batch_overlap": 2})
        assert tracker.batch_all_rounds_times == [[0, 1, 2, 3], [2, 3, 4], [4]]
        for batch, times in ((1, [2, 3, 4]), (0, [0, 1, 2, 3]), (1, [2, 3, 4])):
            tracker.set_batch(batch_number=batch, plotting=False)
            assert tracker.batch_times_list_global == times
            assert list(tracker.batch_times_list) == list(range(len(times)))
            np.testing.assert_array_equal(tracker.hyperstack, expected[times])
        assert sum(call.args == (str(source),) for call in scans.call_args_list) == 1

    reopened = cellSegTrack(str(source), str(results), batch_args=args)
    reopened.load()
    reopened.set_batch(batch_number=1, plotting=False)
    assert reopened.image_files == tracker.image_files
    assert list(reopened.source_indices) == [10, 11, 12, 13, 14]
    np.testing.assert_array_equal(reopened.hyperstack, expected[2:])
