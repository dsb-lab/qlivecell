import json
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.tools.save_tools import load_cells_from_json, save_metadata


def write_movie(path, **metadata):
    image = np.zeros((4, 2, 8, 12), dtype=np.uint16)
    image[:, :, 2:5, 3:6] = 100
    tifffile.imwrite(path, image, ome=True, photometric="minisblack",
                     metadata={"axes": "TZYX", **metadata})
    return image


@pytest.mark.parametrize("metadata,manual,expected_voxel,expected_time", [
    ({"PhysicalSizeY": .30, "PhysicalSizeX": .20, "TimeIncrement": 30},
     None, [None, .30, .20], 90),
    ({}, None, [None, None, None], None),
    ({"PhysicalSizeX": .20}, None, [None, .20, .20], None),
    ({"PhysicalSizeZ": 1.5}, None, [1.5, None, None], None),
    ({}, {"voxel_size_um": [1.5, .30, .20], "time_interval_s": 30}, [1.5, .30, .20], 90),
    ({"PhysicalSizeX": .20}, {"voxel_size_um": [None, .30, None],
                             "elapsed_times_s": [10, 40, 75, 120]}, [None, .30, .20], 110),
    ({"PhysicalSizeX": .20, "PhysicalSizeY": .30, "TimeIncrement": 30},
     {"voxel_size_um": [None, None, .25], "elapsed_times_s": [10, 40, 75, 120],
      "override_metadata": True}, [None, .30, .25], 110),
])
def test_restore_calibration_and_clock(tmp_path, metadata, manual, expected_voxel, expected_time):
    source = tmp_path / "movie.ome.tif"
    image = write_movie(source, **metadata)
    original = source.read_bytes()
    results = tmp_path / "results"
    tracker = cellSegTrack(source, str(results), calibration=manual)
    save_metadata(tracker.metadata, tracker.path_to_save)
    for t, frame in enumerate(image):
        np.save(results / f"{t}.npy", (frame > 0).astype(np.uint16))
    metadata_path = results / "metadata.json"
    before = json.loads(metadata_path.read_bytes())
    reopened = cellSegTrack(source, str(results), plot_args={"wheel_motor": "regular"})
    assert reopened.calibration["voxel_size_um"] == expected_voxel
    assert reopened.calibration == before["calibration"]
    choices = dict(manual or {})
    if "elapsed_times_s" in choices:
        elapsed = choices["elapsed_times_s"]
        choices["elapsed_times_s"] = [t - elapsed[0] for t in elapsed]
    assert before["manual_calibration"] == choices
    reopened.load(restore_metadata=False)
    reopened.plot(update_labels=False, block_plot=False)
    try:
        reopened._time_slider.set_val(4)
        label = "FRAME 4/4" if expected_time is None else f"TIME = {expected_time} s"
        assert reopened.PACP.timetxt.get_text().startswith(label)
        assert [cell.label for cell in reopened.jitcells] == [0]
        cell = reopened.jitcells[0]
        assert list(cell.times) == [0, 1, 2, 3]
        assert list(cell.centers[-1]) == [0, 4, 3]
        for t, frame in enumerate(image):
            np.testing.assert_array_equal(np.load(results / f"{t}.npy"), frame > 0)
    finally:
        plt.close("all")
    assert json.loads(metadata_path.read_bytes())["manual_calibration"] == choices
    assert source.read_bytes() == original


@pytest.mark.parametrize("saved,explicit", [
    ({"time_interval_s": 300}, {"elapsed_times_s": [0, 300, 600, 900]}),
    ({"elapsed_times_s": [4, 304, 604, 904]}, {"time_interval_s": 300}),
    ({"elapsed_times_s": [4, 304, 605, 904]}, {"elapsed_times_s": [0, 300, 601.0000001, 900]}),
    ({"time_interval_s": 300}, {"voxel_size_um": [None, None, np.nextafter(.20, 1.)]}),
])
def test_equivalent_explicit_settings_preserve_original_choices(tmp_path, saved, explicit):
    source = tmp_path / "movie.ome.tif"
    write_movie(source)
    results = tmp_path / "results"
    tracker = cellSegTrack(source, str(results), calibration={
        "voxel_size_um": [None, .30, .20], **saved,
    })
    save_metadata(tracker.metadata, tracker.path_to_save)
    reopened = cellSegTrack(source, str(results), calibration=explicit)
    assert reopened.calibration == tracker.calibration
    assert reopened.metadata.manual_calibration == tracker.metadata.manual_calibration


@pytest.mark.parametrize("replacement,manual,detected", [
    ({"PhysicalSizeY": 300, "PhysicalSizeYUnit": "nm", "PhysicalSizeX": 200,
      "PhysicalSizeXUnit": "nm", "TimeIncrement": .5, "TimeIncrementUnit": "min"}, None, None),
    ({"PhysicalSizeY": .31, "PhysicalSizeX": .20, "TimeIncrement": 30}, None, "voxel_size_um"),
    ({"PhysicalSizeY": .30, "PhysicalSizeX": .20, "TimeIncrement": 31}, None, "timing"),
    ({"PhysicalSizeX": .20, "TimeIncrement": 30}, None, "voxel_size_um"),
    ({"PhysicalSizeY": .31, "PhysicalSizeX": .20, "TimeIncrement": 30},
     {"voxel_size_um": [None, .30, None]}, "Y spacing"),
    ({"PhysicalSizeY": .31, "PhysicalSizeX": .20, "TimeIncrement": 45},
     {"voxel_size_um": [None, .25, None], "time_interval_s": 25, "override_metadata": True}, None),
    ({"PhysicalSizeY": .31, "PhysicalSizeX": .21, "TimeIncrement": 45},
     {"voxel_size_um": [None, .25, None], "time_interval_s": 25, "override_metadata": True}, "voxel_size_um"),
])
def test_current_source_metadata_is_reconciled(tmp_path, replacement, manual, detected):
    source = tmp_path / "movie.ome.tif"
    image = write_movie(source, PhysicalSizeY=.30, PhysicalSizeX=.20, TimeIncrement=30)
    results = tmp_path / "results"
    tracker = cellSegTrack(source, str(results), calibration=manual)
    save_metadata(tracker.metadata, tracker.path_to_save)
    np.save(results / "0.npy", image[0] > 0)
    before = {path: path.read_bytes() for path in results.iterdir() if path.is_file()}
    write_movie(source, **replacement)
    if detected:
        with patch.object(tifffile.TiffFile, "asarray", side_effect=AssertionError("decoded pixels")), \
                patch.object(np, "load", side_effect=AssertionError("read a raster")):
            with pytest.raises(ValueError, match=detected):
                cellSegTrack(source, str(results))
    else:
        reopened = cellSegTrack(source, str(results))
        assert reopened.calibration == tracker.calibration
    assert {path: path.read_bytes() for path in before} == before


@pytest.mark.parametrize("manual,explicit,message", [
    (None, {"voxel_size_um": [None, None, .2]}, "voxel_size_um"),
    (None, {"time_interval_s": 30}, "timing"),
    ({"time_interval_s": 30}, {"elapsed_times_s": [0, 30, 60, 91]}, "timing"),
    ({"elapsed_times_s": [0, 30, 61, 90]}, {"time_interval_s": 30}, "timing"),
    ({"voxel_size_um": [None, .3, .2]}, {"voxel_size_um": [None, .31, None],
                                      "override_metadata": True}, "voxel_size_um"),
])
def test_explicit_calibration_cannot_recalibrate_results(tmp_path, manual, explicit, message):
    source = tmp_path / "movie.ome.tif"
    write_movie(source)
    results = tmp_path / "results"
    tracker = cellSegTrack(source, str(results), calibration=manual)
    save_metadata(tracker.metadata, tracker.path_to_save)
    raster = results / "0.npy"
    np.save(raster, np.zeros((2, 8, 12), dtype=np.uint16))
    metadata_path = results / "metadata.json"
    before = (metadata_path.read_bytes(), raster.read_bytes())
    with patch.object(tifffile.TiffFile, "asarray", side_effect=AssertionError("decoded pixels")):
        with pytest.raises(ValueError, match=message):
            cellSegTrack(source, str(results), calibration=explicit)
    assert (metadata_path.read_bytes(), raster.read_bytes()) == before


def test_single_observation_retains_known_interval(tmp_path):
    source = tmp_path / "single.tif"
    tifffile.imwrite(source, np.zeros((8, 12), dtype=np.uint16))
    results = tmp_path / "results"
    tracker = cellSegTrack(source, str(results), calibration={"time_interval_s": 30})
    save_metadata(tracker.metadata, tracker.path_to_save)
    assert cellSegTrack(source, str(results)).calibration["time_interval_s"] == 30
    with pytest.raises(ValueError, match="timing"):
        cellSegTrack(source, str(results), calibration={"elapsed_times_s": [0]})


def write_single_observation(path, **metadata):
    image = np.zeros((8, 12), dtype=np.uint16)
    image[2:5, 3:6] = 100
    tifffile.imwrite(path, image, ome=True, photometric="minisblack",
                     metadata={"axes": "YX", **metadata})
    return image


@pytest.mark.parametrize("directory", [False, True])
@pytest.mark.parametrize("metadata,manual,interval,elapsed", [
    ({"TimeIncrement": 30}, None, 30, None),
    ({"Plane": {"DeltaT": [5]}}, None, None, [0.]),
    ({"TimeIncrement": 30, "Plane": {"DeltaT": [5]}}, None, 30, None),
    ({"Plane": {"DeltaT": [5]}}, {"time_interval_s": 30}, 30, None),
    ({}, {"elapsed_times_s": [20]}, None, [0.]),
    ({"TimeIncrement": 30}, {"elapsed_times_s": [20]}, 30, None),
    ({"TimeIncrement": 30, "Plane": {"DeltaT": [5]}}, {"elapsed_times_s": [20]}, 30, None),
    ({}, None, None, None),
    ({"TimeIncrement": 30, "Plane": {"DeltaT": [5]}}, {"time_interval_s": 30}, 30, None),
    ({"TimeIncrement": 30, "Plane": {"DeltaT": [5]}},
     {"time_interval_s": 45, "override_metadata": True}, 45, None),
])
def test_single_observation_timing_and_reopen(tmp_path, directory, metadata, manual, interval, elapsed):
    source = tmp_path / "source"
    source.mkdir()
    path = source / "10.tif"
    image = write_single_observation(path, **metadata)
    original = path.read_bytes()
    if not directory:
        source = path
    results = tmp_path / "results"
    tracker = cellSegTrack(source, str(results), calibration=manual)
    expected = {"voxel_size_um": [None, None, None],
                "time_interval_s": interval, "elapsed_times_s": elapsed}
    assert tracker.calibration == expected
    save_metadata(tracker.metadata, tracker.path_to_save)
    raster = results / ("10.npy" if directory else "0.npy")
    np.save(raster, (image[None] > 0).astype(np.uint16))
    metadata_path = results / "metadata.json"
    assert json.loads(metadata_path.read_bytes())["calibration"] == expected

    for supplied in (None, manual):
        reopened = cellSegTrack(source, str(results), calibration=supplied)
        reopened.load()
        assert reopened.calibration == expected
        assert reopened.metadata.manual_calibration == tracker.metadata.manual_calibration
        assert json.loads(metadata_path.read_bytes())["calibration"] == expected
        np.testing.assert_array_equal(np.load(raster), image[None] > 0)

    reopened.plot(update_labels=False, block_plot=False)
    try:
        label = "FRAME 1/1" if interval is None and elapsed is None else "TIME = 0 s"
        assert reopened.PACP.timetxt.get_text().startswith(label)
    finally:
        plt.close("all")
    assert path.read_bytes() == original


def test_single_timestamp_does_not_hide_conflicting_manual_interval(tmp_path):
    source = tmp_path / "single.ome.tif"
    write_single_observation(source, TimeIncrement=30, Plane={"DeltaT": [5]})
    with patch.object(tifffile.TiffFile, "asarray", side_effect=AssertionError("decoded pixels")):
        with pytest.raises(ValueError, match=r"Manual time interval 45 s conflicts with single.ome.tif"):
            cellSegTrack(source, str(tmp_path / "results"), calibration={"time_interval_s": 45})


@pytest.mark.parametrize("manual", [None, {"time_interval_s": 30}])
def test_saved_single_observation_with_lost_interval_is_rejected(tmp_path, manual):
    source = tmp_path / "single.ome.tif"
    metadata = {"TimeIncrement": 30} if manual is None else {}
    image = write_single_observation(source, Plane={"DeltaT": [5]}, **metadata)
    original = source.read_bytes()
    results = tmp_path / "results"
    tracker = cellSegTrack(source, str(results), calibration=manual)
    tracker.metadata.calibration.update(time_interval_s=None, elapsed_times_s=[0.])
    save_metadata(tracker.metadata, tracker.path_to_save)
    raster = results / "0.npy"
    np.save(raster, (image[None] > 0).astype(np.uint16))
    metadata_path = results / "metadata.json"
    before = (metadata_path.read_bytes(), raster.read_bytes())
    for supplied in (None, manual):
        with patch.object(tifffile.TiffFile, "asarray", side_effect=AssertionError("decoded pixels")), \
                patch.object(np, "load", side_effect=AssertionError("read raster")), \
                patch.object(np, "save", side_effect=AssertionError("wrote raster")):
            with pytest.raises(ValueError, match="timing .*differs from saved metadata"):
                cellSegTrack(source, str(results), calibration=supplied)
        assert (metadata_path.read_bytes(), raster.read_bytes()) == before
    assert source.read_bytes() == original


@pytest.mark.parametrize("field,value,message", [
    ("calibration", None, "expected calibration"),
    ("manual_calibration", None, "manual_calibration"),
    ("voxel_size", [1, 1, 1], "obsolete calibration"),
    ("xyresolution", 1, "obsolete calibration"),
    ("zresolution", 1, "obsolete calibration"),
    ("time_step", 1, "obsolete calibration"),
    ("voxel_size_um", [None, .3, None], "lateral dimensions"),
    ("voxel_size_um", [None, .3], "three values"),
    ("time_interval_s", False, "real number"),
    ("elapsed_times_s", [2, 3, 4, 5], "start at zero"),
    ("elapsed_times_s", [0, 1, 1, 2], "strictly increasing"),
    ("elapsed_times_s", [0, 1], "one value per observation"),
])
def test_reject_malformed_or_obsolete_saved_metadata(tmp_path, field, value, message):
    source = tmp_path / "movie.ome.tif"
    write_movie(source)
    results = tmp_path / "results"
    tracker = cellSegTrack(source, str(results))
    save_metadata(tracker.metadata, tracker.path_to_save)
    metadata_path = results / "metadata.json"
    payload = json.loads(metadata_path.read_bytes())
    target = payload["calibration"] if field in payload["calibration"] else payload
    target[field] = value
    metadata_path.write_text(json.dumps(payload))
    before = metadata_path.read_bytes()
    with patch.object(tifffile.TiffFile, "asarray", side_effect=AssertionError("decoded pixels")):
        with pytest.raises(ValueError, match=message):
            cellSegTrack(source, str(results))
    with pytest.raises(ValueError, match=message):
        load_cells_from_json(str(results))
    assert metadata_path.read_bytes() == before


@pytest.mark.parametrize("entry", ["load", "load_without_annotations", "run", "segment", "track"])
def test_open_tracker_checks_disk_calibration_before_reusing_results(tmp_path, entry):
    source = tmp_path / "movie.ome.tif"
    image = write_movie(source)
    results = tmp_path / "results"
    tracker = cellSegTrack(source, str(results), calibration={
        "voxel_size_um": [1.5, .3, .2], "time_interval_s": 30,
    })
    save_metadata(tracker.metadata, tracker.path_to_save)

    reopened = cellSegTrack(source, str(results), segmentation_args={"method": "cellpose3D", "model": None})
    raster = results / "0.npy"
    np.save(raster, (image[0] > 0).astype(np.uint16))
    metadata_path = results / "metadata.json"
    payload = json.loads(metadata_path.read_bytes())
    payload["calibration"]["time_interval_s"] = 31
    metadata_path.write_text(json.dumps(payload))
    before = (metadata_path.read_bytes(), raster.read_bytes())
    with patch.object(np, "load", side_effect=AssertionError("read a raster")), \
            patch.object(np, "save", side_effect=AssertionError("wrote a raster")):
        with pytest.raises(ValueError, match="calibration .*changed after initialization"):
            if entry == "load_without_annotations":
                reopened.load(restore_metadata=False)
            else:
                getattr(reopened, entry)()
    assert (metadata_path.read_bytes(), raster.read_bytes()) == before


@pytest.mark.parametrize("record", ["calibration", "manual_calibration"])
def test_obsolete_interval_key_is_rejected_without_writing_results(tmp_path, record):
    source = tmp_path / "single.ome.tif"
    image = write_single_observation(source)
    results = tmp_path / "results"
    tracker = cellSegTrack(source, str(results), calibration={"time_interval_s": 30})
    save_metadata(tracker.metadata, tracker.path_to_save)
    metadata_path = results / "metadata.json"
    payload = json.loads(metadata_path.read_bytes())
    payload[record]["frame_interval_s"] = payload[record].pop("time_interval_s")
    metadata_path.write_text(json.dumps(payload))
    raster = results / "0.npy"
    np.save(raster, (image[None] > 0).astype(np.uint16))
    before = [path.read_bytes() for path in (source, metadata_path, raster)]
    with patch.object(tifffile.TiffFile, "asarray", side_effect=AssertionError("decoded pixels")), \
            patch.object(np, "load", side_effect=AssertionError("read raster")):
        with pytest.raises(ValueError, match="expected calibration|Unknown calibration parameter"):
            cellSegTrack(source, str(results))
    assert [path.read_bytes() for path in (source, metadata_path, raster)] == before


def test_obsolete_interval_argument_is_rejected(tmp_path):
    source = tmp_path / "single.ome.tif"
    write_single_observation(source)
    results = tmp_path / "results"
    with pytest.raises(ValueError, match="Unknown calibration parameter 'frame_interval_s'"):
        cellSegTrack(source, str(results), calibration={"frame_interval_s": 30})
    assert not results.exists()
