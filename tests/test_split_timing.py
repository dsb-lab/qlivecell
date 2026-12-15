import json
import shutil
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree

import matplotlib.pyplot as plt
import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack, separate_times_hyperstack, tif_reader_5D
from qlivecell.celltrack import celltrack
from qlivecell.celltrack.core.tools import input_tools
from qlivecell.celltrack.core.tools.save_tools import read_split_times


MANIFEST = "qlivecell_dataset.json"
DATE = "2025-02-01T10:00:00.125+01:00"


@pytest.mark.parametrize("times, raw, unit, interval, date, expected, manifest", [
    (3, None, "s", 5, None, (300., None), False),
    (3, None, "s", None, None, (None, None), False),
    (3, [0, 5, 10], "min", None, None, (None, [0., 300., 600.]), True),
    (3, [0, 300, 610], "s", 5, None, (None, [0., 300., 610.]), True),
    (3, [5125, 305125, 615625], "ms", None, DATE, (None, [0., 300., 610.5]), True),
    (3, [0, 300, 610.5], "s", None, DATE, (None, [0., 300., 610.5]), False),
    (3, [0, .1, .2], "µs", None, DATE, (None, [0., .0000001, .0000002]), True),
    (3, [0, 300, 610], "s", None, "2025-02-01T10:00:00.1250001+01:00", (None, [0., 300., 610.]), True),
    (3, [0, 300, 610], "s", None, "2025-02-01T10:00:00", (None, [0., 300., 610.]), True),
    (1, None, "s", 5, DATE, (300., None), False),
    (1, [9], "s", 5, DATE, (300., None), False),
    (1, [9], "s", None, None, (None, [0.]), False),
])
def test_split_preserves_timing(tmp_path, times, raw, unit, interval, date, expected, manifest):
    source = tmp_path / "source.ome.tif"
    image = (np.arange(times*2*4*7, dtype=np.uint16) + 600).reshape(times, 2, 4, 7)
    fields = {"axes": "TZYX", "PhysicalSizeZ": 1.5, "PhysicalSizeY": .30, "PhysicalSizeX": .20}
    if raw is not None:
        fields["Plane"] = {"DeltaT": [time for time in raw for z in range(2)], "DeltaTUnit": [unit]*2*times}
    if interval is not None:
        fields.update(TimeIncrement=interval, TimeIncrementUnit="min")
    if date is not None:
        fields["AcquisitionDate"] = date
    tifffile.imwrite(source, image, ome=True, photometric="minisblack", metadata=fields)
    before = source.read_bytes()

    separate_times_hyperstack(str(tmp_path) + "/", source.name, name_format="t{:03d}")
    split = tmp_path / "source.ome"
    files = [f"t{t:03d}.ome.tif" for t in range(times)]
    assert (split / MANIFEST).exists() == manifest
    if manifest:
        assert json.loads((split / MANIFEST).read_text()) == {
            "image_files": files, "elapsed_times_s": expected[1],
        }
    for t, name in enumerate(files):
        with tifffile.TiffFile(split / name) as tif:
            ome_image = ElementTree.fromstring(tif.ome_metadata).find("{*}Image")
            pixels = ome_image.find("{*}Pixels")
            planes = pixels.findall("{*}Plane")
            if interval is None:
                assert "TimeIncrement" not in pixels.attrib
            else:
                assert float(pixels.get("TimeIncrement")) == interval
                assert pixels.get("TimeIncrementUnit") == "min"
            if raw is None:
                assert not planes
            else:
                assert [(p.get("TheT"), p.get("TheZ"), p.get("TheC")) for p in planes] == [
                    ("0", "0", "0"), ("0", "1", "0"),
                ]
                assert [float(p.get("DeltaT")) for p in planes] == [raw[t]]*2
                assert [p.get("DeltaTUnit") for p in planes] == [unit]*2
            tag = ome_image.findtext("{*}AcquisitionDate")
            if date == DATE and times == 1:
                assert tag == "2025-02-01T09:00:00.125000+00:00"
            elif date == DATE and raw == [0, 300, 610.5]:
                assert tag == ["2025-02-01T09:00:00.125000+00:00",
                               "2025-02-01T09:05:00.125000+00:00",
                               "2025-02-01T09:10:10.625000+00:00"][t]
            elif date == DATE and raw == [0, .1, .2] and t == 0:
                assert tag == "2025-02-01T09:00:00.125000+00:00"
            elif date == "2025-02-01T10:00:00.1250001+01:00" and t == 0:
                assert tag == "2025-02-01T09:00:00.1250001+00:00"
            else:
                assert tag is None

    actual = read_split_times(split, range(times), name_format="t{:03d}")
    assert actual.dtype == image.dtype
    np.testing.assert_array_equal(actual[:, :, 0], image)
    direct = cellSegTrack(source, str(tmp_path / "direct"))
    split_tracker = cellSegTrack(split, str(tmp_path / "results"), batch_args={"name_format": "t{:03d}"})
    assert split_tracker.calibration == direct.calibration == {
        "voxel_size_um": [1.50, .30, .20], "time_interval_s": expected[0], "elapsed_times_s": expected[1],
    }
    assert source.read_bytes() == before


def test_split_remaps_sparse_plane_offsets_in_channel_order(tmp_path):
    source = tmp_path / "movie.ome.tif"
    image = (np.arange(2*3*2*4*7, dtype=np.uint16) + 600).reshape(2, 3, 2, 4, 7)
    planes = []
    for t in range(2):
        for c in range(2):
            for z in range(3):
                if z == 1:
                    planes.append({})
                else:
                    planes.append({"DeltaT": 1000*t + 100*c + 10*z, "DeltaTUnit": "ms"})
    tifffile.imwrite(source, image.transpose(0, 2, 1, 3, 4), ome=True, photometric="minisblack",
                     metadata={"axes": "TCZYX", "Plane": planes, "Channel": {"Name": ["red", "green"]}})
    before = source.read_bytes()
    separate_times_hyperstack(str(tmp_path) + "/", source.name)
    split = tmp_path / "movie.ome"
    assert not (split / MANIFEST).exists()
    for t in range(2):
        output = split / f"{t}.ome.tif"
        with tifffile.TiffFile(output) as tif:
            pixels = ElementTree.fromstring(tif.ome_metadata).find(".//{*}Pixels")
            assert [c.get("Name") for c in pixels.findall("{*}Channel")] == ["red", "green"]
            recorded = pixels.findall("{*}Plane")
            assert [(int(p.get("TheT")), int(p.get("TheZ")), int(p.get("TheC")),
                     float(p.get("DeltaT")), p.get("DeltaTUnit")) for p in recorded if p.get("DeltaT")] == [
                (0, z, c, 1000*t + 100*c + 10*z, "ms") for z in (0, 2) for c in range(2)
            ]
        part, header = tif_reader_5D(output)
        assert header["elapsed_times_s"] is None
        np.testing.assert_array_equal(part[0], image[t])
    assert source.read_bytes() == before


def test_split_preserves_imagej_acquisition_interval(tmp_path):
    source = tmp_path / "movie.tif"
    image = np.arange(60, dtype=np.uint16).reshape(2, 5, 6)
    tifffile.imwrite(source, image, imagej=True, metadata={"axes": "TYX", "finterval": 5, "tunit": "min", "fps": 20})
    separate_times_hyperstack(str(tmp_path) + "/", source.name)
    output = tmp_path / "movie"
    assert not (output / MANIFEST).exists()
    tracker = cellSegTrack(output, str(tmp_path / "results"))
    assert tracker.calibration["time_interval_s"] == 300
    assert tracker.calibration["elapsed_times_s"] is None


@pytest.mark.parametrize("record, message", [
    ("{", MANIFEST),
    ("[]", "Expected one image_files"),
    ('{"image_files":[],"image_files":[],"elapsed_times_s":[]}', "Expected one image_files"),
    ({"image_files": ["0.ome.tif", "1.ome.tif"], "elapsed_times_s": [0, 1], "voxel_size": []},
     "Expected one image_files"),
    ({"image_files": ["1.ome.tif", "0.ome.tif"], "elapsed_times_s": [0, 1]}, "in order"),
    ({"image_files": ["0.ome.tif", "0.ome.tif"], "elapsed_times_s": [0, 1]}, "in order"),
    ({"image_files": ["1.ome.tif"], "elapsed_times_s": [0]}, "in order"),
    ({"image_files": ["0.ome.tif", "1.ome.tif", "2.ome.tif"], "elapsed_times_s": [0, 1, 2]}, "in order"),
    ({"image_files": ["../0.ome.tif", "1.ome.tif"], "elapsed_times_s": [0, 1]}, "in order"),
    ({"image_files": ["0.ome.tif", "1.ome.tif"], "elapsed_times_s": [0]}, "one value"),
    ({"image_files": ["0.ome.tif", "1.ome.tif"], "elapsed_times_s": [3, 4]}, "start at zero"),
    ({"image_files": ["0.ome.tif", "1.ome.tif"], "elapsed_times_s": [0, 0]}, "strictly increasing"),
    ({"image_files": ["0.ome.tif", "1.ome.tif"], "elapsed_times_s": [0, -1]}, "nonnegative"),
    ({"image_files": ["0.ome.tif", "1.ome.tif"], "elapsed_times_s": [0, float("inf")]}, "finite"),
    ({"image_files": ["0.ome.tif", "1.ome.tif"], "elapsed_times_s": [0, True]}, "real number"),
])
def test_manifest_validation_precedes_decoding_and_results(tmp_path, record, message):
    data = tmp_path / "images"
    data.mkdir()
    for index in range(2):
        (data / f"{index}.ome.tif").write_bytes(b"manifest is checked before reading the TIFF")
    manifest = data / MANIFEST
    manifest.write_text(record if isinstance(record, str) else json.dumps(record))
    results = tmp_path / "results"
    with patch.object(tifffile.TiffFile, "asarray", side_effect=AssertionError("decoded a TIFF")):
        with pytest.raises(ValueError, match=message):
            cellSegTrack(data, str(results), calibration={"time_interval_s": 1, "override_metadata": True})
    assert not results.exists()


@pytest.mark.parametrize("change, message", [
    ("missing", "must be consecutive"),
    ("extra", "in order"),
    ("duplicate", "Duplicate TIFF identifier"),
])
def test_manifest_keeps_numeric_file_association(tmp_path, change, message):
    names = ["4.ome.tif", "5.ome.tif", "6.ome.tif"]
    paths = names.copy()
    if change == "missing":
        paths.remove("5.ome.tif")
    elif change == "extra":
        paths.append("7.ome.tiff")
    else:
        paths.append("04.TIF")
    for path in paths:
        (tmp_path / path).touch()
    (tmp_path / MANIFEST).write_text(json.dumps({"image_files": names, "elapsed_times_s": [0, 1, 2]}))
    results = tmp_path / "results"
    with pytest.raises(ValueError, match=message):
        cellSegTrack(tmp_path, str(results))
    assert not results.exists()


@pytest.mark.parametrize("partial", [False, True])
def test_manifest_date_conflicts_cannot_be_overridden(tmp_path, partial):
    names = [f"{i}.ome.tif" for i in range(3)]
    for i, name in enumerate(names):
        fields = {"axes": "YX"}
        if not partial or i != 1:
            fields["AcquisitionDate"] = ["2025-02-01T09:00:00Z", "2025-02-01T09:05:00Z",
                                         "2025-02-01T09:10:00Z"][i]
        tifffile.imwrite(tmp_path / name, np.zeros((4, 7), np.uint16), ome=True, metadata=fields)
    (tmp_path / MANIFEST).write_text(json.dumps({"image_files": names, "elapsed_times_s": [0, 300, 610]}))
    results = tmp_path / "results"
    with patch.object(tifffile.TiffFile, "asarray", side_effect=AssertionError("decoded TIFF")):
        with pytest.raises(ValueError, match="qlivecell_dataset.json conflicts with AcquisitionDate"):
            cellSegTrack(tmp_path, str(results), calibration={"time_interval_s": 300, "override_metadata": True})
    assert not results.exists()


def test_manifest_timing_uses_existing_manual_override_policy(tmp_path):
    names = [f"{i}.ome.tif" for i in range(3)]
    for i, name in enumerate(names):
        tifffile.imwrite(tmp_path / name, np.zeros((4, 7), np.uint16), ome=True, metadata={
            "axes": "YX", "TimeIncrement": 2, "TimeIncrementUnit": "s",
            "AcquisitionDate": f"2025-02-01T09:00:0{[0, 3, 7][i]}Z",
        })
    (tmp_path / MANIFEST).write_text(json.dumps({"image_files": names, "elapsed_times_s": [0, 3, 7]}))
    tracker = cellSegTrack(tmp_path, str(tmp_path / "default"))
    assert tracker.calibration["elapsed_times_s"] == [0, 3, 7]
    assert tracker.calibration["time_interval_s"] is None
    with pytest.raises(ValueError, match="Manual time_interval_s conflicts"):
        cellSegTrack(tmp_path, str(tmp_path / "conflict"), calibration={"time_interval_s": 2})
    tracker = cellSegTrack(tmp_path, str(tmp_path / "override"),
                           calibration={"time_interval_s": 2, "override_metadata": True})
    assert tracker.calibration["elapsed_times_s"] is None
    assert tracker.calibration["time_interval_s"] == 2


def test_manifest_relocates_and_preserves_saved_batch_clock(tmp_path):
    source = tmp_path / "movie.ome.tif"
    image = np.zeros((5, 8, 12), dtype=np.uint16)
    for t in range(5):
        image[t, 2:5, 2+t:5+t] = 1000
    elapsed = [0, 300, 610, 910, 1240]
    tifffile.imwrite(source, image, ome=True, metadata={"axes": "TYX", "Plane": {"DeltaT": elapsed}})
    before = source.read_bytes()
    separate_times_hyperstack(str(tmp_path) + "/", source.name)
    relocated = tmp_path / "relocated"
    shutil.move(tmp_path / "movie.ome", relocated)
    results = tmp_path / "results"

    model = SimpleNamespace(eval=lambda frame, **kwargs: ((frame.squeeze() > 0).astype(np.uint16),))
    tracking = {"distance_th": 7.5, "distance_th_units": "px"}
    with patch.object(celltrack, "read_dataset_elapsed_times", wraps=celltrack.read_dataset_elapsed_times) as read:
        tracker = cellSegTrack(relocated, str(results), batch_args={"batch_size": 3, "batch_overlap": 1},
                               segmentation_args={"method": "cellpose2D", "model": model},
                               tracking_args=tracking)
        tracker.run()
        assert tracker.calibration["elapsed_times_s"] == elapsed
        assert read.call_count == 1
        tracker = cellSegTrack(relocated, str(results), batch_args={"batch_size": 4, "batch_overlap": 2},
                               tracking_args=tracking)
        tracker.load()
        assert tracker.calibration["elapsed_times_s"] == elapsed
        tracker.set_batch(batch_number=1)
        tracker.plot(update_labels=False, block_plot=False)
        try:
            assert tracker.PACP.timetxt.get_text().startswith("TIME = 610 s")
            tracker.PACP.batch_scroll(-1)
            assert tracker.PACP.timetxt.get_text().startswith("TIME = 0 s")
            tracker.PACP.batch_scroll(1)
            assert tracker.PACP.timetxt.get_text().startswith("TIME = 610 s")
            tracker._time_slider.set_val(5)
            assert tracker.PACP.timetxt.get_text().startswith("TIME = 1240 s")
            assert read.call_count == 2
        finally:
            plt.close("all")

    metadata = json.loads((results / "metadata.json").read_text())
    assert metadata["calibration"]["elapsed_times_s"] == elapsed
    assert metadata["manual_calibration"] == {}
    saved = {file: file.read_bytes() for file in results.iterdir() if file.is_file()}
    manifest = relocated / MANIFEST
    record = json.loads(manifest.read_text())
    record["elapsed_times_s"][-1] += 5
    manifest.write_text(json.dumps(record))
    with patch.object(tifffile.TiffFile, "asarray", side_effect=AssertionError("decoded changed input")):
        with pytest.raises(ValueError, match="Calibration timing .* differs"):
            cellSegTrack(relocated, str(results))
    assert {file: file.read_bytes() for file in saved} == saved
    assert source.read_bytes() == before


@pytest.mark.parametrize("timing", [None, [0, 2, 5]])
def test_existing_manifest_prevents_split_before_opening_source(tmp_path, timing):
    source = tmp_path / "movie.ome.tif"
    fields = {"axes": "TYX"}
    if timing is not None:
        fields["Plane"] = {"DeltaT": timing}
    tifffile.imwrite(source, np.zeros((3, 4, 7), np.uint16), ome=True, metadata=fields)
    before = source.read_bytes()
    split = tmp_path / "movie.ome"
    split.mkdir()
    manifest = split / MANIFEST
    manifest.write_bytes(b"existing contents")
    with patch.object(input_tools, "TiffFile", side_effect=AssertionError("opened source")):
        with pytest.raises(FileExistsError, match="already contains a dataset manifest"):
            separate_times_hyperstack(str(tmp_path) + "/", source.name)
    assert manifest.read_bytes() == b"existing contents"
    assert list(split.iterdir()) == [manifest]
    assert source.read_bytes() == before


@pytest.mark.parametrize("late_collision", [False, True])
def test_manifest_is_created_exclusively_after_tiff_writes(tmp_path, late_collision):
    source = tmp_path / "movie.ome.tif"
    tifffile.imwrite(source, np.zeros((3, 4, 7), np.uint16), ome=True,
                     metadata={"axes": "TYX", "Plane": {"DeltaT": [0, 2, 5]}})
    before = source.read_bytes()
    output = tmp_path / "movie.ome"
    manifest = output / MANIFEST
    write = tifffile.imwrite
    destinations = []

    def write_tiff(file, *args, **kwargs):
        assert not manifest.exists()
        destinations.append(file.name)
        if len(destinations) == 3:
            if not late_collision:
                raise OSError("fake TIFF writer failure")
            manifest.write_bytes(b"created after preflight")
        return write(file, *args, **kwargs)

    with patch.object(tifffile, "imwrite", side_effect=write_tiff):
        with pytest.raises(FileExistsError if late_collision else OSError):
            separate_times_hyperstack(str(tmp_path) + "/", source.name)
    assert len(destinations) == 3
    if late_collision:
        assert manifest.read_bytes() == b"created after preflight"
    else:
        assert not manifest.exists()
    assert source.read_bytes() == before
