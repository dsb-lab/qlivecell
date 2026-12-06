from collections import Counter
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.tools import experiment_calibration
from qlivecell.celltrack.core.tools.input_tools import inspect_tiff_source
from qlivecell.celltrack.core.tools.save_tools import read_split_times, save_CT_info


def write_directory(path, metadata):
    path.mkdir()
    images = np.arange(len(metadata)*2*6*8, dtype=np.uint16).reshape(len(metadata), 2, 6, 8)
    for i, fields in enumerate(metadata):
        tifffile.imwrite(path / f"{10+i}.tif", images[i], ome=True,
                         photometric="minisblack", metadata={"axes": "ZYX", **fields})
    return images[:, :, None]


def test_single_tiff_metadata_calibration(tmp_path):
    path = tmp_path / "movie.tif"
    image = np.arange(3*2*6*8, dtype=np.uint16).reshape(3, 2, 6, 8)
    tifffile.imwrite(path, image, imagej=True, photometric="minisblack",
                     resolution=(5, (10, 3)),
                     metadata={"axes": "TZYX", "spacing": 1.5, "unit": "um",
                               "finterval": .5, "tunit": "min"})
    before = path.read_bytes()
    tracker = cellSegTrack(str(path), str(tmp_path / "results"), tracking_args={"time_step": 9})
    assert tracker.calibration == {
        "voxel_size_um": [1.5, .30, .20], "frame_interval_s": 30, "elapsed_times_s": None,
    }
    assert tracker._track_args["time_step"] == 9
    np.testing.assert_array_equal(tracker.hyperstack, image[:1, :, None])
    assert tracker.hyperstack.dtype == image.dtype
    assert path.read_bytes() == before


@pytest.mark.parametrize("manual,voxel,interval,elapsed", [
    (None, [None, None, None], None, None),
    ({"voxel_size_um": (1.5, .25, .20), "frame_interval_s": 300},
     [1.5, .25, .20], 300, None),
    ({"voxel_size_um": (1.5, None, None)}, [1.5, None, None], None, None),
    ({"voxel_size_um": np.array([1.5, .25, .20]), "elapsed_times_s": np.array([0, 300, 610])},
     [1.5, .25, .20], None, [0, 300, 610]),
    ({"elapsed_times_s": [5, 305, 615]}, [None, None, None], None, [0, 300, 610]),
    ({"voxel_size_um": None, "frame_interval_s": None, "elapsed_times_s": None,
      "override_metadata": None}, [None, None, None], None, None),
])
def test_manual_calibration_with_no_metadata(tmp_path, manual, voxel, interval, elapsed):
    path = tmp_path / "movie.tif"
    tifffile.imwrite(path, np.zeros((3, 2, 6, 8), dtype=np.uint16),
                     photometric="minisblack", metadata={"axes": "TZYX"})
    tracker = cellSegTrack(str(path), str(tmp_path / "results"), calibration=manual)
    assert tracker.calibration == {
        "voxel_size_um": voxel, "frame_interval_s": interval, "elapsed_times_s": elapsed,
    }
    assert tracker.metadata["voxel_size"] == [1, 1, 1]


@pytest.mark.parametrize("manual,message", [
    ([], "calibration must be a dictionary"),
    ({"voxel_size": [1, 1, 1]}, "Unknown calibration parameter"),
    ({"voxel_size_um": [1, 1]}, "three values in ZYX"),
    ({"voxel_size_um": [1, 1, 1, 1]}, "three values in ZYX"),
    ({"voxel_size_um": [1, 0, None]}, "finite and positive"),
    ({"voxel_size_um": [-1, None, None]}, "finite and positive"),
    ({"voxel_size_um": [None, float("nan"), 1]}, "finite and positive"),
    ({"voxel_size_um": [None, float("inf"), 1]}, "finite and positive"),
    ({"voxel_size_um": [True, None, None]}, "real number"),
    ({"voxel_size_um": [1, 1, [1]]}, "real number"),
    ({"frame_interval_s": 0}, "finite and positive"),
    ({"frame_interval_s": -5}, "finite and positive"),
    ({"frame_interval_s": float("inf")}, "finite and positive"),
    ({"frame_interval_s": float("nan")}, "finite and positive"),
    ({"frame_interval_s": "30"}, "real number"),
    ({"elapsed_times_s": [0, 30]}, "one value per observation"),
    ({"elapsed_times_s": [0, 30, 0]}, "strictly increasing"),
    ({"elapsed_times_s": [0, 30, 30]}, "strictly increasing"),
    # Subtracting the origin rounds the two distinct later times to the same float.
    ({"elapsed_times_s": [1, 2**53 + 4, 2**53 + 6]}, "strictly increasing after normalization"),
    ({"elapsed_times_s": [-1, 0, 9]}, "finite and nonnegative"),
    ({"elapsed_times_s": [0, None, 9]}, "real number"),
    ({"elapsed_times_s": [0, 3, float("nan")]}, "finite and nonnegative"),
    ({"frame_interval_s": 30, "elapsed_times_s": [0, 30, 60]}, "Supply either"),
    ({"override_metadata": 1}, "override_metadata must be True, False or None"),
])
def test_invalid_manual_calibration_fails_before_pixel_loading(tmp_path, manual, message):
    path = tmp_path / "movie.tif"
    tifffile.imwrite(path, np.zeros((3, 6, 8), dtype=np.uint16),
                     photometric="minisblack", metadata={"axes": "TYX"})
    with patch.object(tifffile.TiffFile, "asarray", side_effect=AssertionError("decoded a TIFF")):
        with pytest.raises(ValueError, match=message):
            cellSegTrack(str(path), str(tmp_path / "results"), calibration=manual)
    assert not list((tmp_path / "results").glob("*.npy"))


@pytest.mark.parametrize("missing,known", [("X", "Y"), ("Y", "X")])
def test_single_lateral_dimension_is_inferred_only_after_header_read(tmp_path, missing, known):
    path = tmp_path / "movie.tif"
    tifffile.imwrite(path, np.zeros((2, 6, 8), dtype=np.uint16), ome=True,
                     photometric="minisblack", metadata={"axes": "TYX", f"PhysicalSize{known}": .25})
    with patch.object(experiment_calibration, "printfancy") as warning:
        tracker = cellSegTrack(str(path), str(tmp_path / "results"))
    warning.assert_called_once_with(
        f"Calibration warning. {missing} spacing is missing. Assuming it equals {known}. "
        "Resulting voxel_size_um (ZYX) = [None, 0.25, 0.25]."
    )
    assert tracker.calibration["voxel_size_um"] == [None, .25, .25]
    _, _, _, raw = inspect_tiff_source(path, None, read_calibration=True)
    assert raw["voxel_size"] == ([None, .25, None] if missing == "X" else [None, None, .25])


def test_manual_dimension_fills_partial_spatial_calibration(tmp_path):
    source = tmp_path / "images"
    write_directory(source, [{"PhysicalSizeX": 200, "PhysicalSizeXUnit": "nm"}] * 2)
    manual = {"voxel_size_um": (1.5, .30, None)}
    with patch.object(experiment_calibration, "printfancy") as warning:
        tracker = cellSegTrack(str(source), str(tmp_path / "results"), calibration=manual)
    assert tracker.calibration["voxel_size_um"] == pytest.approx([1.5, .30, .20])
    assert manual == {"voxel_size_um": (1.5, .30, None)}
    warning.assert_not_called()


def test_complementary_metadata_and_equivalent_units_resolve_without_xy_inference(tmp_path):
    source = tmp_path / "images"
    write_directory(source, [
        {"PhysicalSizeX": .20, "PhysicalSizeZ": 1.5},
        {"PhysicalSizeY": .30, "PhysicalSizeZ": 1500, "PhysicalSizeZUnit": "nm"},
        {"PhysicalSizeX": 200, "PhysicalSizeXUnit": "nm", "PhysicalSizeY": .30},
    ])
    with patch.object(experiment_calibration, "printfancy") as warning:
        tracker = cellSegTrack(str(source), str(tmp_path / "results"))
    assert tracker.calibration["voxel_size_um"] == pytest.approx([1.5, .30, .20])
    assert [call.args[0] for call in warning.call_args_list] == [
        "Calibration warning. Z spacing is missing in 1 of 3 TIFFs. Using the shared 1.5 µm declared by 10.tif.",
        "Calibration warning. Y spacing is missing in 1 of 3 TIFFs. Using the shared 0.3 µm declared by 11.tif.",
        "Calibration warning. X spacing is missing in 1 of 3 TIFFs. Using the shared 0.2 µm declared by 10.tif.",
    ]


def test_equivalent_calibration_and_manual_values_are_accepted(tmp_path):
    source = tmp_path / "images"
    write_directory(source, [
        {"PhysicalSizeX": .20, "PhysicalSizeY": .30, "PhysicalSizeZ": 1.5, "TimeIncrement": .5,
         "TimeIncrementUnit": "min"},
        {"PhysicalSizeX": 200, "PhysicalSizeY": 300, "PhysicalSizeZ": 1500, "PhysicalSizeXUnit": "nm",
         "PhysicalSizeYUnit": "nm", "PhysicalSizeZUnit": "nm", "TimeIncrement": 30000,
         "TimeIncrementUnit": "ms"},
    ])
    with patch.object(experiment_calibration, "printfancy") as warning:
        tracker = cellSegTrack(str(source), str(tmp_path / "results"),
                               calibration={"voxel_size_um": (1.5, .30, .20), "frame_interval_s": 30})
    assert tracker.calibration == {
        "voxel_size_um": [1.5, .30, .20], "frame_interval_s": 30, "elapsed_times_s": None,
    }
    warning.assert_not_called()


@pytest.mark.parametrize("override", [False, True])
def test_directory_spatial_conflict_requires_an_explicit_value_and_override(tmp_path, override):
    source = tmp_path / "images"
    write_directory(source, [
        {"PhysicalSizeX": .20, "PhysicalSizeY": .30},
        {"PhysicalSizeX": .25, "PhysicalSizeY": .30},
    ])
    manual = {"voxel_size_um": (None, None, .275) if override else (1.5, None, None),
              "override_metadata": True}
    results = tmp_path / "results"
    if override:
        with patch.object(experiment_calibration, "printfancy") as warning:
            tracker = cellSegTrack(str(source), str(results), calibration=manual)
        assert tracker.calibration["voxel_size_um"] == [None, .30, .275]
        warning.assert_called_once_with(
            "Calibration warning. Manual X spacing 0.275 µm overrides TIFF metadata including 10.tif (0.2 µm)."
        )
    else:
        with patch.object(tifffile.TiffFile, "asarray", side_effect=AssertionError("decoded a TIFF")):
            with pytest.raises(ValueError, match=r"Conflicting X spacing.*10.tif.*0.2 µm.*11.tif.*0.25 µm"):
                cellSegTrack(str(source), str(results), calibration=manual)


def test_manual_spatial_conflict_is_rejected_by_default(tmp_path):
    source = tmp_path / "images"
    write_directory(source, [{"PhysicalSizeZ": 1.5}] * 2)
    with pytest.raises(ValueError, match=r"Manual Z spacing 2 µm conflicts with 10.tif \(1.5 µm\)"):
        cellSegTrack(str(source), str(tmp_path / "results"), calibration={"voxel_size_um": (2, None, None)})


@pytest.mark.parametrize("manual_times", [None, [0, 30, 90, 120], [100, 130, 190, 220]])
def test_single_tiff_recorded_times_take_precedence_over_nominal_interval(tmp_path, manual_times):
    path = tmp_path / "movie.tif"
    tifffile.imwrite(path, np.zeros((4, 6, 8), dtype=np.uint16), ome=True,
                     photometric="minisblack",
                     metadata={"axes": "TYX", "TimeIncrement": 30,
                               "AcquisitionDate": "2025-01-02T03:04:05Z",
                               "Plane": {"DeltaT": [5, 35, 95, 125]}})
    with patch.object(experiment_calibration, "printfancy") as warning:
        tracker = cellSegTrack(str(path), str(tmp_path / "results"),
                               calibration={"elapsed_times_s": manual_times})
    assert tracker.calibration["elapsed_times_s"] == [0, 30, 90, 120]
    assert tracker.calibration["frame_interval_s"] is None
    warning.assert_called_once_with(
        "Calibration warning. Using recorded acquisition times from movie.tif in place of the 30 s interval in movie.tif."
    )
    _, _, _, raw = inspect_tiff_source(path, None, read_calibration=True)
    assert raw["elapsed_times_s"] == [5, 35, 95, 125]
    assert raw["acquisition_datetime"] == "2025-01-02T03:04:05+00:00"


@pytest.mark.parametrize("fields,manual,interval,elapsed,messages", [
    ([{"TimeIncrement": 30}, {}, {"TimeIncrement": .5, "TimeIncrementUnit": "min"}],
     None, 30, None, ("frame interval is missing in 1 of 3",)),
    ([{"AcquisitionDate": "2025-01-02T03:04:05Z", "TimeIncrement": 30},
      {"AcquisitionDate": "2025-01-02T04:04:35+01:00", "TimeIncrement": 10},
      {"AcquisitionDate": "2025-01-02T03:05:35Z", "TimeIncrement": 90}],
     None, None, [0, 30, 90], ("recorded acquisition times",)),
    ([{"AcquisitionDate": "2025-01-02T03:04:05Z"},
      {"AcquisitionDate": "2025-01-02T04:04:35+01:00"},
      {"AcquisitionDate": "2025-01-02T03:05:35Z"}],
     {"elapsed_times_s": [5, 35, 95]}, None, [0, 30, 90], ()),
    ([{"AcquisitionDate": "2025-01-02T03:04:05Z", "TimeIncrement": 30},
      {"TimeIncrement": 30}, {"AcquisitionDate": "2025-01-02T03:05:05Z", "TimeIncrement": 30}],
     None, 30, None, ("AcquisitionDate is missing in 1 of 3",)),
    ([{"AcquisitionDate": "2025-01-02T03:04:05Z", "TimeIncrement": 30},
      {}, {"AcquisitionDate": "2025-01-02T03:05:35Z", "TimeIncrement": 30}],
     None, None, None, ("AcquisitionDate is missing in 1 of 3", "Leaving acquisition timing unknown")),
    ([{"AcquisitionDate": "2025-01-02T03:04:05Z"}, {},
      {"AcquisitionDate": "2025-01-02T03:05:35Z"}],
     {"elapsed_times_s": [0, 35, 90]}, None, [0, 35, 90], ("AcquisitionDate is missing in 1 of 3",)),
    ([{"AcquisitionDate": "2025-01-02T03:04:05Z"}, {"AcquisitionDate": "2025-01-02T03:04:35Z"},
      {"AcquisitionDate": "2025-01-02T03:05:05Z"}],
     {"frame_interval_s": 30}, None, [0, 30, 60], ()),
    ([{"Plane": {"DeltaT": [x, x]}} for x in (100, 110, 125)],
     None, None, None, ()),
])
def test_directory_timing_resolution(tmp_path, fields, manual, interval, elapsed, messages):
    source = tmp_path / "images"
    write_directory(source, fields)
    with patch.object(experiment_calibration, "printfancy") as warning:
        tracker = cellSegTrack(str(source), str(tmp_path / "results"), calibration=manual)
    assert tracker.calibration == {
        "voxel_size_um": [None, None, None], "frame_interval_s": interval, "elapsed_times_s": elapsed,
    }
    assert warning.call_count == len(messages)
    for message, call in zip(messages, warning.call_args_list):
        assert message in call.args[0]


@pytest.mark.parametrize("fields,calibration,error,expected", [
    ([{"TimeIncrement": 30}, {"TimeIncrement": 45}], None,
     r"Conflicting frame interval.*10.tif.*30 s.*11.tif.*45 s", None),
    ([{"TimeIncrement": 30}, {"TimeIncrement": 45}], {"frame_interval_s": 25, "override_metadata": True},
     None, (25, None)),
    ([{"TimeIncrement": 30}] * 2, {"frame_interval_s": 25},
     r"Manual frame interval 25 s conflicts with 10.tif", None),
    ([{"TimeIncrement": 30}] * 2, {"elapsed_times_s": [0, 25]},
     r"Manual elapsed_times_s conflicts with the 30 s interval in 10.tif", None),
    ([{"TimeIncrement": 30}, {"TimeIncrement": 45}],
     {"elapsed_times_s": [0, 25], "override_metadata": True}, None, (None, [0, 25])),
    ([{"AcquisitionDate": "2025-01-02T03:04:05Z"}, {"AcquisitionDate": "2025-01-02T03:04:25Z"}],
     {"frame_interval_s": 25}, r"frame_interval_s conflicts with recorded acquisition times", None),
    ([{"AcquisitionDate": "2025-01-02T03:04:05Z"}, {"AcquisitionDate": "2025-01-02T03:04:25Z"}],
     {"frame_interval_s": 25, "override_metadata": True}, None, (25, None)),
    ([{"AcquisitionDate": "2025-01-02T03:04:05Z"}, {"AcquisitionDate": "2025-01-02T03:04:25Z"}],
     {"elapsed_times_s": [0, 25]}, r"elapsed_times_s conflicts with recorded acquisition times", None),
    ([{"AcquisitionDate": "2025-01-02T03:04:05Z"}, {"AcquisitionDate": "2025-01-02T03:04:05Z"}],
     None, r"AcquisitionDate is not strictly increasing from 10.tif to 11.tif", None),
    ([{"AcquisitionDate": "2025-01-02T03:04:25Z"}, {"AcquisitionDate": "2025-01-02T03:04:05Z"}],
     {"elapsed_times_s": [0, 25], "override_metadata": True}, None, (None, [0, 25])),
    ([{"AcquisitionDate": "2025-01-02T03:04:05Z"}, {}, {"AcquisitionDate": "2025-01-02T03:04:25Z"}],
     {"frame_interval_s": 25}, r"AcquisitionDate implies 20 s from 10.tif to 12.tif", None),
])
def test_temporal_conflicts_and_explicit_overrides(tmp_path, fields, calibration, error, expected):
    source = tmp_path / "images"
    write_directory(source, fields)
    with patch.object(experiment_calibration, "printfancy") as warning:
        if error is not None:
            with patch.object(tifffile.TiffFile, "asarray", side_effect=AssertionError("decoded a TIFF")):
                with pytest.raises(ValueError, match=error):
                    cellSegTrack(str(source), str(tmp_path / "results"), calibration=calibration)
            warning.assert_not_called()
        else:
            tracker = cellSegTrack(str(source), str(tmp_path / "results"), calibration=calibration)
            assert (tracker.calibration["frame_interval_s"], tracker.calibration["elapsed_times_s"]) == expected
            assert warning.call_count == 1
            assert "overrides" in warning.call_args.args[0]


def test_calibration_is_independent_of_batches_and_image_requests(tmp_path):
    source = tmp_path / "images"
    dates = ("03:04:05", "03:04:35", "03:05:05", "03:06:05", "03:06:35")
    fields = [{"PhysicalSizeX": .20, "AcquisitionDate": f"2025-01-02T{date}Z"} for date in dates]
    images = write_directory(source, fields)
    filenames = [f"{i}.tif" for i in range(10, 15)]
    original = [(source / name).read_bytes() for name in filenames]
    expected = {"voxel_size_um": [None, .20, .20], "frame_interval_s": None,
                "elapsed_times_s": [0, 30, 60, 120, 150]}
    opens, decodes = Counter(), Counter()
    open_tiff = tifffile.TiffFile.__init__
    decode_tiff = tifffile.TiffFile.asarray

    def record_open(tif, path, *args, **kwargs):
        opens[Path(path).name] += 1
        return open_tiff(tif, path, *args, **kwargs)

    def record_decode(tif, *args, **kwargs):
        decodes[tif.filename] += 1
        return decode_tiff(tif, *args, **kwargs)

    with patch.object(os, "scandir", wraps=os.scandir) as scans, \
            patch.object(tifffile.TiffFile, "__init__", record_open), \
            patch.object(tifffile.TiffFile, "asarray", record_decode), \
            patch.object(experiment_calibration, "printfancy") as warning:
        results = tmp_path / "results"
        tracker = cellSegTrack(str(source), str(results), batch_args={"batch_size": 3, "batch_overlap": 1})
        assert opens - decodes == Counter(filenames)
        assert decodes == {"10.tif": 1}
        assert tracker.calibration == expected
        assert tracker.source_indices == [10, 11, 12, 13, 14]
        raster = np.zeros((2, 6, 8), dtype=np.uint16)
        raster[:, 2:5, 3:6] = 1
        for index in tracker.source_indices:
            np.save(results / f"{index}.npy", raster)
        save_CT_info(tracker.CT_info, tracker.path_to_save)

        tracker.load(batch_args={"batch_size": 4, "batch_overlap": 2})
        for batch, times in ((1, [2, 3, 4]), (0, [0, 1, 2, 3]), (1, [2, 3, 4])):
            tracker.set_batch(batch_number=batch, plotting=False)
            assert tracker.batch_times_list_global == times
            assert tracker.calibration == expected
            np.testing.assert_array_equal(tracker.hyperstack, images[times])
        times = [4, 0, 4]
        selected, _ = read_split_times(str(source), times, image_files=tracker.image_files)
        np.testing.assert_array_equal(selected, images[times])
        assert tracker.calibration == expected
        assert opens - decodes == Counter(filenames)
        assert sum(call.args == (str(source),) for call in scans.call_args_list) == 1
        assert warning.call_count == 1
        assert "Y spacing is missing. Assuming it equals X." in warning.call_args.args[0]
    assert [(source / name).read_bytes() for name in filenames] == original
