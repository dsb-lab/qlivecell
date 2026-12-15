from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack, tif_reader_5D
from qlivecell.qlivecell import save_4Dstack_labels
from qlivecell.celltrack.core.tools import save_tools
from qlivecell.celltrack.core.tools.cell_tools import extract_jitcells_from_label_stack


@pytest.mark.parametrize("times, slices, voxel, interval, elapsed", [
    (4, 2, [1.50, .30, .20], 300., None),
    (4, 2, [1.50, .30, None], None, [0., 300., 600., 900.]),
    (4, 2, [1.50, None, .20], None, [0., 300., 610., 925.]),
    (4, 2, [None, .30, .20], None, None),
    (4, 1, [None, None, None], None, [0., 300., 610., 925.]),
    (1, 1, [1.50, .30, .20], 300., None),
    (1, 2, [None, None, None], None, [0.]),
])
def test_export_preserves_native_labels_and_timing(tmp_path, times, slices, voxel, interval, elapsed):
    expected = np.zeros((times, slices, 8, 11), dtype=np.uint16)
    for t in (0, times - 1):
        expected[t, :, 1:4, 2:5] = 8
        expected[t, :, 2, 3] = 0
        expected[t, :, 6, 8] = 8
        expected[t, -1, 5:7, 1:3] = 65535
    cells = extract_jitcells_from_label_stack(expected)
    metadata = SimpleNamespace(times=times, slices=slices, stack_dims=(8, 11),
                           calibration={"voxel_size_um": voxel, "time_interval_s": interval,
                                        "elapsed_times_s": elapsed})
    save_4Dstack_labels(tmp_path, "labels", cells, metadata)
    output = tmp_path / "labels.ome.tif"
    assert list(tmp_path.iterdir()) == [output]
    with tifffile.TiffFile(output) as tif:
        assert tif.series[0].kind == "ome"
        raw = tif.asarray()
        np.testing.assert_array_equal(raw.reshape(expected.shape), expected)
        assert raw.dtype == np.uint16
        pixels = ElementTree.fromstring(tif.ome_metadata).find(".//{*}Pixels")
        assert [int(pixels.get(f"Size{axis}")) for axis in "TZCYX"] == [times, slices, 1, 8, 11]
        assert pixels.get("Type") == "uint16"
        for axis, value in zip("ZYX", voxel):
            key = f"PhysicalSize{axis}"
            if value is None:
                assert key not in pixels.attrib and f"{key}Unit" not in pixels.attrib
            else:
                assert float(pixels.attrib[key]) == value and pixels.attrib[f"{key}Unit"] == "µm"
        if interval is None:
            assert pixels.get("TimeIncrement") is None
        else:
            assert float(pixels.get("TimeIncrement")) == interval and pixels.get("TimeIncrementUnit") == "s"
        recorded = [(p.get("TheT"), p.get("TheZ"), p.get("TheC"), float(p.get("DeltaT")), p.get("DeltaTUnit"))
                    for p in pixels.findall("{*}Plane") if "DeltaT" in p.attrib]
        assert recorded == ([] if elapsed is None else [(str(t), "0", "0", value, "s")
                                                       for t, value in enumerate(elapsed)])
        assert ElementTree.fromstring(tif.ome_metadata).find(".//{*}AcquisitionDate") is None
    image, actual = tif_reader_5D(output)
    np.testing.assert_array_equal(image, expected[:, :, None])
    assert image.dtype == np.uint16
    assert actual["voxel_size"] == (voxel if slices > 1 else [None, *voxel[1:]])
    assert actual["time_interval_s"] == interval and actual["elapsed_times_s"] == elapsed
    assert actual["acquisition_datetime"] is None


def test_export_uses_tracker_effective_calibration_and_global_positions(tmp_path):
    source = tmp_path / "movie.ome.tif"
    shape = (5, 2, 7, 9)
    tifffile.imwrite(source, np.zeros(shape, np.uint16), ome=True, photometric="minisblack",
                     metadata={"axes": "TZYX", "PhysicalSizeZ": 2, "PhysicalSizeY": .40,
                               "PhysicalSizeX": .40, "TimeIncrement": 10})
    original = source.read_bytes()
    manual = {"voxel_size_um": [1.5, .30, .20], "elapsed_times_s": [8, 308, 618, 928, 1238],
              "override_metadata": True}
    tracker = cellSegTrack(source, str(tmp_path / "results"), calibration=manual,
                           batch_args={"batch_size": 3, "batch_overlap": 1})
    expected = np.zeros(shape, dtype=np.uint16)
    expected[3, :, 1:4, 2:5] = 8
    expected[4, :, 1:4, 3:6] = 8
    cells = extract_jitcells_from_label_stack(expected)

    save_4Dstack_labels(tmp_path, "labels", cells, tracker.metadata)
    exported, calibration = tif_reader_5D(tmp_path / "labels.ome.tif")
    np.testing.assert_array_equal(exported[:, :, 0], expected)
    assert calibration["voxel_size"] == [1.5, .30, .20]
    assert calibration["elapsed_times_s"] == [0, 300, 610, 920, 1230]
    assert calibration["time_interval_s"] is None
    assert source.read_bytes() == original


@pytest.mark.parametrize("forced_big", [False, True])
def test_export_all_background_and_bigtiff(tmp_path, forced_big):
    metadata = SimpleNamespace(times=3, slices=2, stack_dims=(4, 1), calibration={})
    imwrite = tifffile.imwrite
    if forced_big:
        with patch.object(save_tools, "imwrite", side_effect=lambda *args, **kwargs: imwrite(
                *args, bigtiff=True, **kwargs)):
            save_4Dstack_labels(tmp_path, "empty", [], metadata)
    else:
        save_4Dstack_labels(tmp_path, "empty", [], metadata)
    output = tmp_path / "empty.ome.tif"
    with tifffile.TiffFile(output) as tif:
        assert tif.is_bigtiff == forced_big
        assert tif.series[0].kind == "ome"
    exported, _ = tif_reader_5D(output)
    assert exported.shape == (3, 2, 1, 4, 1) and exported.dtype == np.uint16
    assert not np.any(exported)


@pytest.mark.parametrize("kind", ["file", "source", "symlink"])
def test_export_preserves_existing_destination(tmp_path, kind):
    filename = tmp_path / "labels.ome.tif"
    if kind == "file":
        filename.write_bytes(b"existing destination")
    else:
        source = tmp_path / "source.ome.tif"
        tifffile.imwrite(source, np.full((4, 7), 1200, np.uint16), ome=True, metadata={"axes": "YX"})
        if kind == "source":
            filename.hardlink_to(source)
        else:
            filename.symlink_to(source)
    before = filename.read_bytes()
    with patch.object(save_tools.np, "zeros", side_effect=AssertionError("allocated a raster")):
        with pytest.raises(FileExistsError):
            save_4Dstack_labels(tmp_path, "labels", [], None)
    assert filename.read_bytes() == before
    if kind != "file":
        assert source.read_bytes() == before


@pytest.mark.parametrize("change, message", [
    ("axes", "requires TZYX axes"),
    ("shape", "positive integer TZYX dimensions"),
    ("interval", "time_interval_s must be finite"),
    ("elapsed", "one value per observation"),
    ("voxel", "voxel_size_um"),
    ("t", "time is outside"),
    ("z", "slice is outside"),
    ("x", "coordinate is outside"),
    ("y", "coordinate is outside"),
])
def test_export_rejects_bad_geometry_or_calibration_before_writing(tmp_path, change, message):
    expected = np.zeros((2, 2, 4, 7), dtype=np.uint16)
    expected[0, 0, 1, 2] = 2
    cells = extract_jitcells_from_label_stack(expected)
    metadata = SimpleNamespace(times=2, slices=2, stack_dims=(4, 7), calibration={})
    axes = "TYXZ" if change == "axes" else "TZYX"
    if change == "shape":
        metadata.stack_dims = (0, 7)
    elif change == "interval":
        metadata.calibration["time_interval_s"] = float("nan")
    elif change == "elapsed":
        metadata.calibration["elapsed_times_s"] = [0]
    elif change == "voxel":
        metadata.calibration["voxel_size_um"] = [None, .20, -1]
    elif change == "t":
        cells[0].times[0] = -1
    elif change == "z":
        cells[0].zs[0][0] = 2
    elif change == "x":
        cells[0].masks[0][0][0, 0] = 7
    elif change == "y":
        cells[0].masks[0][0][0, 1] = 4
    existing = tmp_path / "unrelated.tif"
    existing.write_bytes(b"preserve these bytes")
    with pytest.raises(ValueError, match=message):
        save_4Dstack_labels(tmp_path, "labels", cells, metadata, imagejformat=axes)
    assert list(tmp_path.iterdir()) == [existing]
    assert existing.read_bytes() == b"preserve these bytes"


def test_export_exclusive_creation_protects_late_destination(tmp_path):
    filename = tmp_path / "labels.ome.tif"
    metadata = SimpleNamespace(times=1, slices=1, stack_dims=(4, 7), calibration={})
    raster = np.ones((1, 1, 4, 7), np.uint16)
    cells = extract_jitcells_from_label_stack(raster)
    compute = save_tools.compute_labels_stack

    def add_destination(*args, **kwargs):
        filename.write_bytes(b"created after preflight")
        return compute(*args, **kwargs)

    with patch.object(save_tools, "compute_labels_stack", side_effect=add_destination):
        with pytest.raises(FileExistsError):
            save_4Dstack_labels(tmp_path, "labels", cells, metadata)
    assert filename.read_bytes() == b"created after preflight"
