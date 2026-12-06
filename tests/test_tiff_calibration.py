from collections import Counter
import re
import struct
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell.celltrack.core.tools.input_tools import inspect_tiff_source, tif_reader_5D


@pytest.mark.parametrize("resolution,metadata,expected", [
    ((4, 4), {"unit": "um", "spacing": 1.5}, [1.5, .25, .25]),
    ((5, (10, 3)), {"unit": "um", "spacing": 1.5}, [1.5, .30, .20]),
    ((5, (10, 3)), {"unit": r"\u00B5m", "spacing": 1.5}, [1.5, .30, .20]),
    (((1, 250), (1, 250)), {"unit": "nm", "spacing": 1500}, [1.5, .25, .25]),
    ((5, (1, 300)), {"unit": "um", "yunit": "nm", "zunit": "nm", "spacing": 1500},
     [1.5, .30, .20]),
    ((4, 4), {"unit": "um"}, [None, .25, .25]),
    ((4, 4), {"zunit": "mm", "spacing": .0015}, [1.5, None, None]),
    ((4, 4), {"spacing": 1.5}, [None, None, None]),
    (None, {"unit": "um", "spacing": 1.5}, [1.5, None, None]),
])
def test_imagej_spatial_calibration(tmp_path, resolution, metadata, expected):
    path = tmp_path / "image.tif"
    image = np.arange(2*6*8, dtype=np.uint16).reshape(2, 6, 8)
    tifffile.imwrite(path, image, imagej=True, photometric="minisblack", resolution=resolution,
                     metadata=dict(axes="ZYX", **metadata))
    shape, dtype, axes, cal = inspect_tiff_source(path, None, read_calibration=True)
    assert (shape, dtype, axes) == ((1, 2, 1, 6, 8), image.dtype, "ZYX")
    assert cal["voxel_size"] == pytest.approx(expected)


@pytest.mark.parametrize("options,metadata,expected", [
    ({"resolution": (40000, 40000), "resolutionunit": "CENTIMETER"}, {},
     [None, .25, .25]),
    ({"resolution": (101600, 101600), "resolutionunit": "INCH"}, {},
     [None, .25, .25]),
    ({"resolution": (5, 4), "resolutionunit": "NONE"}, {}, [None, None, None]),
    ({}, {}, [None, None, None]),
    ({"imagej": True, "resolution": (5, 4)}, {"unit": "um"}, [None, .25, .20]),
    ({"imagej": True, "resolution": (40000, 40000), "resolutionunit": "CENTIMETER"},
     {"unit": "cm"}, [None, .25, .25]),
    ({"imagej": True, "resolution": (50000, (100000, 3)), "resolutionunit": "CENTIMETER"},
     {"unit": "um"}, [None, .30, .20]),
    ({"imagej": True, "resolution": (72, 72), "resolutionunit": "INCH"}, {}, [None]*3),
    ({"imagej": True, "resolution": (40000, (1, 300)), "resolutionunit": "CENTIMETER"},
     {"unit": "cm", "yunit": "nm"}, [None, .30, .25]),
    ({"imagej": True, "resolution": (40000, (1, 300)), "resolutionunit": "CENTIMETER"},
     {"yunit": "nm"}, [None, .30, .25]),
])
def test_planar_calibration(tmp_path, options, metadata, expected):
    path = tmp_path / "plane.tif"
    image = np.arange(48, dtype=np.uint16).reshape(6, 8)
    tifffile.imwrite(path, image, photometric="minisblack", metadata={"axes": "YX", **metadata},
                     **options)
    data, metadata = tif_reader_5D(path, read_calibration=True)
    np.testing.assert_array_equal(data, image[None, None, None])
    assert metadata["calibration"]["voxel_size"] == pytest.approx(expected)


def test_missing_resolution_tag_preserves_other_axis(tmp_path):
    path = tmp_path / "partial.tif"
    tifffile.imwrite(path, np.zeros((6, 8), dtype=np.uint16), imagej=True, resolution=(5, 4),
                     metadata={"unit": "um"})
    with tifffile.TiffFile(path) as tif:
        offset = tif.pages[0].tags["YResolution"].offset
        byteorder = tif.byteorder
    with path.open("r+b") as output:
        output.seek(offset)
        output.write(struct.pack(byteorder + "H", 65000))
    _, _, _, cal = inspect_tiff_source(path, None, read_calibration=True)
    assert cal["voxel_size"] == [None, None, .20]


def test_shaped_calibration_matches_split_writer(tmp_path):
    path = tmp_path / "shaped.tif"
    image = np.arange(2*6*8, dtype=np.float64).reshape(2, 1, 6, 8)
    tifffile.imwrite(path, image, imagej=False, ome=False, photometric="minisblack",
                     planarconfig="contig", extrasamples=(), resolution=(5, (10, 3)),
                     resolutionunit="INCH",  # Match tifffile's default in existing splits.
                     metadata={"axes": "ZCYX", "unit": "um", "spacing": 1.5})
    before = path.read_bytes()
    with tifffile.TiffFile(path) as tif:
        assert tif.series[0].kind == "shaped"
        assert int(tif.pages[0].tags["ResolutionUnit"].value) == 2

    data, metadata = tif_reader_5D(path, read_calibration=True)
    assert metadata["calibration"]["voxel_size"] == pytest.approx([1.5, .30, .20])
    assert data.dtype == image.dtype
    np.testing.assert_array_equal(data, image[None])
    assert path.read_bytes() == before


@pytest.mark.parametrize("resolution,unit,calibration,expected", [
    (None, None, {"PhysicalSizeX": .20, "PhysicalSizeXUnit": "µm",
                  "PhysicalSizeY": 300, "PhysicalSizeYUnit": "nm",
                  "PhysicalSizeZ": 1500, "PhysicalSizeZUnit": "nm"}, [1.5, .30, .20]),
    ((50000, 40000), "CENTIMETER",
     {"PhysicalSizeX": .20, "PhysicalSizeY": .25, "PhysicalSizeZ": 1.5}, [1.5, .25, .20]),
    ((50000, 40000), "CENTIMETER", {"PhysicalSizeY": .25}, [None, .25, .20]),
    ((50000, 40000), "CENTIMETER", {"PhysicalSizeX": .20}, [None, .25, .20]),
    (None, None, {"PhysicalSizeX": 1, "PhysicalSizeXUnit": "reference frame"}, [None]*3),
    (None, None, {}, [None]*3),
])
def test_ome_spatial_calibration(tmp_path, resolution, unit, calibration, expected):
    path = tmp_path / "ome.tif"
    tifffile.imwrite(path, np.zeros((2, 6, 8), dtype=np.uint16), ome=True, photometric="minisblack",
                     metadata=dict(axes="ZYX", **calibration), resolution=resolution,
                     resolutionunit=unit)
    _, _, _, cal = inspect_tiff_source(path, None, read_calibration=True)
    assert cal["voxel_size"] == pytest.approx(expected)


@pytest.mark.parametrize("format,fields,resolution_unit,message", [
    ("imagej", {"spacing": -1, "unit": "um"}, "NONE", "spacing"),
    ("imagej", {"spacing": 0, "unit": "um"}, "NONE", "spacing"),
    ("imagej", {"spacing": float("inf"), "unit": "um"}, "NONE", "spacing"),
    ("imagej", {"spacing": float("nan"), "unit": "um"}, "NONE", "spacing"),
    ("imagej", {"spacing": "abc", "unit": "um"}, "NONE", "spacing"),
    ("imagej", {"unit": "um"}, "INCH", "conflicting TIFF and imagej units"),
    ("ome", {"PhysicalSizeY": 0}, "NONE", "PhysicalSizeY"),
    ("ome", {"PhysicalSizeZ": -1}, "NONE", "PhysicalSizeZ"),
    ("ome", {"PhysicalSizeX": float("nan")}, "NONE", "PhysicalSizeX"),
    ("ome", {"PhysicalSizeX": 1, "PhysicalSizeXUnit": "pc"}, "NONE", "unsupported unit"),
    ("ome", {"PhysicalSizeX": .20}, "CENTIMETER", "conflicts with TIFF XResolution"),
])
def test_invalid_or_conflicting_spacing(tmp_path, format, fields, resolution_unit, message):
    path = tmp_path / "invalid.tif"
    tifffile.imwrite(path, np.zeros((2, 6, 8), dtype=np.uint16), photometric="minisblack",
                     imagej=format == "imagej", ome=format == "ome", resolution=(40000, 40000),
                     resolutionunit=resolution_unit, metadata=dict(axes="ZYX", **fields))
    with pytest.raises(ValueError, match=f"invalid.tif: .*{message}"), patch.object(
            tifffile.TiffFile, "asarray", side_effect=AssertionError("decoded a TIFF")):
        tif_reader_5D(path, read_calibration=True)


def test_zero_resolution_is_invalid_when_calibrated(tmp_path):
    path = tmp_path / "zero.tif"
    tifffile.imwrite(path, np.zeros((6, 8), dtype=np.uint16), imagej=True, resolution=(4, 4),
                     metadata={"unit": "um"})
    with tifffile.TiffFile(path, mode="r+") as tif:
        tif.pages[0].tags["XResolution"].overwrite((0, 1))
    with pytest.raises(ValueError, match="XResolution must be finite and positive"):
        inspect_tiff_source(path, None, read_calibration=True)


@pytest.mark.parametrize("metadata,expected", [
    ({"finterval": 30}, 30),
    ({"finterval": 30, "tunit": "seconds"}, 30),
    ({"finterval": 30000, "tunit": "ms"}, 30),
    ({"finterval": 30000000, "tunit": r"\u00B5s"}, 30),
    ({"finterval": .5, "tunit": "min", "fps": 99}, 30),
    ({"finterval": 1/120, "tunit": "h"}, 30),
    ({"fps": 2}, None),
    ({"finterval": 10, "tunit": "frames"}, None),
    ({}, None),
])
def test_imagej_frame_interval(tmp_path, metadata, expected):
    path = tmp_path / "movie.tif"
    tifffile.imwrite(path, np.zeros((3, 6, 8), dtype=np.uint16), imagej=True,
                     photometric="minisblack", metadata=dict(axes="TYX", **metadata))
    _, _, _, cal = inspect_tiff_source(path, None, read_calibration=True)
    assert cal["frame_interval_s"] == pytest.approx(expected)
    assert cal["elapsed_times_s"] is None


@pytest.mark.parametrize("format,field", [("imagej", "finterval"), ("ome", "TimeIncrement")])
@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), "abc"])
def test_invalid_frame_interval(tmp_path, format, field, value):
    path = tmp_path / "movie.tif"
    tifffile.imwrite(path, np.zeros((3, 6, 8), dtype=np.uint16), photometric="minisblack",
                     imagej=format == "imagej", ome=format == "ome",
                     metadata={"axes": "TYX", field: value})
    with pytest.raises(ValueError, match=f"{field} must be finite and positive"):
        inspect_tiff_source(path, None, read_calibration=True)


@pytest.mark.parametrize("fields,values,units,expected_interval,expected_elapsed", [
    ({"TimeIncrement": 15000, "TimeIncrementUnit": "ms"}, None, None, 15, None),
    ({"TimeIncrement": 15}, None, None, 15, None),
    ({}, [0, 0, .5, .5, 1.5, 1.5], ["min"]*6, None, [0, 30, 90]),
    ({}, [5, 5000, .5, 30, 90000, .025],
     ["s", "ms", "min", "s", "ms", "h"], None, [5, 30, 90]),
    ({"TimeIncrement": 30}, [5, 5, 35, 35, 65, 65], None, 30, [5, 35, 65]),
    ({"TimeIncrement": 30}, [0, 0, 30, 30, 90, 90], None, 30, [0, 30, 90]),
    ({}, [0, 0.1, 30, 30.1, 90, 90.1], None, None, None),
    ({"TimeIncrement": 30}, [0, 0.1, 30, 30.1, 90, 90.1], None, 30, None),
    ({}, [0, None, None, 30, 90, None], None, None, None),
    ({}, [0, 0, None, None, 90, 90], None, None, None),
    ({}, [0, None, 30, None, 90, None], None, None, [0, 30, 90]),
])
def test_ome_acquisition_timing(tmp_path, fields, values, units, expected_interval, expected_elapsed):
    path = tmp_path / "movie.tif"
    metadata = dict(axes="TZYX", **fields)
    if values is not None:
        metadata["Plane"] = []
        for i, value in enumerate(values):
            plane = {} if value is None else {"DeltaT": value}
            if value is not None and units is not None:
                plane["DeltaTUnit"] = units[i]
            metadata["Plane"].append(plane)
    tifffile.imwrite(path, np.zeros((3, 2, 6, 8), dtype=np.uint16), ome=True,
                     photometric="minisblack", metadata=metadata)
    _, _, _, cal = inspect_tiff_source(path, None, read_calibration=True)
    assert cal["frame_interval_s"] == pytest.approx(expected_interval)
    assert cal["elapsed_times_s"] == pytest.approx(expected_elapsed)


@pytest.mark.parametrize("values,message", [
    ([0, 0, 90, 90, 30, 30], "strictly increasing in TheT order"),
    ([0, 0, 0, 0, 30, 30], "strictly increasing in TheT order"),
    ([-1, -1, 30, 30, 90, 90], "DeltaT must be finite and nonnegative"),
    ([0, 0, float("inf"), 30, 90, 90], "DeltaT must be finite and nonnegative"),
])
def test_ome_invalid_plane_timing(tmp_path, values, message):
    path = tmp_path / "movie.tif"
    tifffile.imwrite(path, np.zeros((3, 2, 6, 8), dtype=np.uint16), ome=True,
                     photometric="minisblack",
                     metadata={"axes": "TZYX", "Plane": {"DeltaT": values}})
    with pytest.raises(ValueError, match=message):
        inspect_tiff_source(path, None, read_calibration=True)



@pytest.mark.parametrize("invalid", [False, True])
def test_ome_plane_timing_uses_the_t_index(tmp_path, invalid):
    path = tmp_path / "movie.tif"
    tifffile.imwrite(path, np.zeros((3, 6, 8), dtype=np.uint16), ome=True,
                     photometric="minisblack",
                     metadata={"axes": "TYX", "Plane": {"DeltaT": [0, 30, 90]}})
    with tifffile.TiffFile(path, mode="r+") as tif:
        xml = tif.ome_metadata
        planes = re.findall(r"<Plane [^>]+/>", xml)
        assert len(planes) == 3
        if invalid:
            reordered = planes[2].replace('TheT="2"', 'TheT="3"') + planes[1] + planes[0]
        else:
            reordered = planes[2] + planes[1] + planes[0]
        tif.pages[0].tags["ImageDescription"].overwrite(xml.replace("".join(planes), reordered))
    if invalid:
        with pytest.raises(ValueError, match="plane indices are outside the TIFF shape"):
            inspect_tiff_source(path, None, read_calibration=True)
    else:
        _, _, _, cal = inspect_tiff_source(path, None, read_calibration=True)
        assert cal["elapsed_times_s"] == [0, 30, 90]


@pytest.mark.parametrize("date,expected", [
    ("2025-01-02T03:04:05.250Z", "2025-01-02T03:04:05.250000+00:00"),
    ("2025-01-02T04:04:05.250+01:00", "2025-01-02T03:04:05.250000+00:00"),
    ("2025-01-02T03:04:05.250", None),
    (None, None),
])
def test_ome_per_file_acquisition_date(tmp_path, date, expected):
    path = tmp_path / "9000.tif"
    metadata = {"axes": "YX", "PhysicalSizeZ": 3}
    if date is not None:
        metadata["AcquisitionDate"] = date
    tifffile.imwrite(path, np.zeros((6, 8), dtype=np.uint16), ome=True,
                     datetime="2020:03:04 01:02:03", metadata=metadata)
    _, _, _, cal = inspect_tiff_source(path, None, read_calibration=True)
    assert cal == {"voxel_size": [None]*3, "frame_interval_s": None,
                   "elapsed_times_s": None, "acquisition_datetime": expected}


@pytest.mark.parametrize("format", ["imagej", "ome", "shaped"])
def test_calibration_reuses_header_and_preserves_pixels(tmp_path, format):
    path = tmp_path / "movie.tif"
    image = (np.arange(3*2*6*8, dtype=np.uint16) + 2000).reshape(3, 2, 6, 8)
    tifffile.imwrite(path, image, imagej=format == "imagej", ome=format == "ome",
                     photometric="minisblack", metadata={"axes": "TZYX"})
    before = path.read_bytes()
    opens = tifffile.TiffFile.__init__
    pixels = tifffile.TiffFile.asarray
    calls = Counter()

    def open_tiff(tif, *args, **kwargs):
        calls["header"] += 1
        opens(tif, *args, **kwargs)

    def decode(tif, *args, **kwargs):
        calls["pixels"] += 1
        return pixels(tif, *args, **kwargs)

    with patch.object(tifffile.TiffFile, "__init__", open_tiff), patch.object(
            tifffile.TiffFile, "asarray", decode):
        header = inspect_tiff_source(path, None)
        assert calls == {"header": 1}
        calls.clear()
        calibrated = inspect_tiff_source(path, None, read_calibration=True)
        assert calls == {"header": 1}
        assert calibrated[:3] == header == ((3, 2, 1, 6, 8), image.dtype, "TZYX")
        calls.clear()
        unchanged, legacy = tif_reader_5D(path)
        assert calls == {"header": 1, "pixels": 1}
        calls.clear()
        data, metadata = tif_reader_5D(path, read_calibration=True)
        assert calls == {"header": 1, "pixels": 1}
    assert metadata.pop("calibration") == calibrated[3]
    assert metadata == legacy
    assert data.dtype == unchanged.dtype == image.dtype
    np.testing.assert_array_equal(data, image[:, :, None])
    np.testing.assert_array_equal(data, unchanged)
    assert path.read_bytes() == before
