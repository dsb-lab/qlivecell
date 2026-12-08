from collections import Counter
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.tools.save_tools import read_split_times


@pytest.mark.parametrize("first_dtype,second_dtype,shape,options,message", [
    ("uint16", "uint16", (1, 2, 2, 7, 8), {}, "expected Y=6, found Y=7"),
    ("uint16", "uint16", (1, 2, 2, 6, 9), {}, "expected X=8, found X=9"),
    ("uint16", "uint16", (1, 3, 2, 6, 8), {}, "expected Z=2, found Z=3"),
    ("uint16", "uint16", (1, 2, 3, 6, 8), {}, "expected C=2, found C=3"),
    ("uint16", "uint16", (1, 2, 1, 6, 8), {}, "expected C=2, found C=1"),
    ("uint16", "uint16", (2, 2, 2, 6, 8), {}, "expected one time point per TIFF, found 2"),
    ("uint16", "uint32", (1, 2, 2, 6, 8), {}, "expected dtype uint16, found uint32"),
    ("uint64", "float64", (1, 2, 2, 6, 8), {}, "expected dtype uint64, found float64"),
    ("uint8", "uint64", (1, 2, 2, 6, 8),
     {"dtype": "uint8", "intensity_range": (0, 1020)}, "dtype uint64"),
    ("uint16", "uint8", (1, 2, 2, 6, 8),
     {"dtype": "uint16"}, "expected dtype uint16, found uint8"),
    ("uint8", "float16", (1, 2, 2, 6, 8),
     {"dtype": "uint8", "intensity_range": (0, 1020)}, "dtype float16"),
])
def test_incompatible_directory_rejected_before_decode_and_stacking(
    tmp_path, first_dtype, second_dtype, shape, options, message,
):
    source = tmp_path / "images"
    source.mkdir()
    results = tmp_path / "results"
    results.mkdir()
    saved = results / "0.npy"
    np.save(saved, np.ones((2, 6, 8), dtype=np.uint16))
    original = saved.read_bytes()
    marker = 2**53 + 1 if first_dtype == "uint64" else 71
    first = np.full((1, 2, 2, 6, 8), marker, dtype=first_dtype)
    second = np.arange(np.prod(shape), dtype=second_dtype).reshape(shape)
    for name, pixels in (("t0010.tif", first), ("t0011.tif", second)):
        tifffile.imwrite(source / name, pixels, photometric="minisblack", metadata={"axes": "TZCYX"})

    naming = {"name_format": "t{:04d}"}
    args = dict(naming, **options)
    with patch.object(tifffile.TiffFile, "asarray", side_effect=AssertionError("decoded a TIFF")):
        with pytest.raises(ValueError, match=message) as error:
            cellSegTrack(str(source), str(results), analysis_channel=0, batch_args=args)
    assert "t0011.tif" in str(error.value)
    assert list(results.glob("*.npy")) == [saved]
    assert saved.read_bytes() == original

    with pytest.raises(ValueError, match=message) as error:
        read_split_times(str(source), [0, 1], channels=[0], **naming, **options)
    assert "t0011.tif" in str(error.value)


@pytest.mark.parametrize("axes,metadata,message", [
    (None, {}, "ambiguous TIFF axes"),
    ("ZYX", {"axes": "CYX"}, "conflict with TIFF axes"),
])
def test_later_header_uses_existing_axis_policy(tmp_path, axes, metadata, message):
    source = tmp_path / "images"
    source.mkdir()
    pixels = np.arange(96, dtype=np.uint16).reshape(2, 6, 8)
    tifffile.imwrite(source / "0.tif", pixels, photometric="minisblack", metadata={"axes": "ZYX"})
    tifffile.imwrite(source / "1.tif", pixels, photometric="minisblack", metadata=metadata)
    results = tmp_path / "results"
    with patch.object(tifffile.TiffFile, "asarray", side_effect=AssertionError("decoded a TIFF")):
        with pytest.raises(ValueError, match=message) as error:
            cellSegTrack(str(source), str(results), batch_args={"axes": axes})
    assert "1.tif" in str(error.value)
    assert not list(results.glob("*.npy"))


def test_corrupt_header_identifies_source_file(tmp_path):
    source = tmp_path / "images"
    source.mkdir()
    tifffile.imwrite(source / "0.tif", np.zeros((6, 8), dtype=np.uint16), photometric="minisblack")
    (source / "1.tif").write_bytes(b"corrupt")
    results = tmp_path / "results"
    with patch.object(tifffile.TiffFile, "asarray", side_effect=AssertionError("decoded a TIFF")):
        with pytest.raises(ValueError, match="1.tif: could not read TIFF header"):
            cellSegTrack(str(source), str(results))
    assert not list(results.glob("*.npy"))


def test_missing_singleton_axes_and_tiff_byte_order_are_compatible(tmp_path):
    source = tmp_path / "images"
    source.mkdir()
    expected = np.arange(144, dtype=np.uint16).reshape(3, 1, 1, 6, 8) + 300
    for t, (pixels, axes, byteorder) in enumerate((
        (expected[0, 0, 0], "YX", "<"),
        (expected[1, 0], "CYX", ">"),
        (expected[2:3], "TZCYX", "<"),
    )):
        tifffile.imwrite(source / f"{t}.tif", pixels, photometric="minisblack",
                         metadata={"axes": axes}, byteorder=byteorder)

    tracker = cellSegTrack(str(source), str(tmp_path / "results"))
    np.testing.assert_array_equal(tracker.hyperstack, expected[:1])
    times = [2, 0, 1, 2]
    selected = read_split_times(str(source), times)
    assert selected.dtype == expected.dtype
    np.testing.assert_array_equal(selected, expected[times])


@pytest.mark.parametrize("mode", ["native", "automatic", "rescale"])
def test_compatible_headers_through_tracking_and_reopen(tmp_path, mode):
    source = tmp_path / "images"
    source.mkdir()
    filenames = [f"t{i:04d}.tif" for i in range(10, 15)]
    original = np.empty((5, 2, 2, 8, 12), dtype=np.uint16)
    labels = np.zeros((5, 2, 8, 12), dtype=np.uint16)
    dtypes = (np.uint16,) * 5
    if mode == "rescale":
        dtypes = (np.uint8, np.int16, np.float32, np.uint32, np.float64)
    for t, (filename, dtype) in enumerate(zip(filenames, dtypes)):
        original[t, :, 0] = 4 * (10 + 3 * t)
        original[t, :, 1] = 4 * (20 + 7 * t)
        original[t, 1, 1] += 4
        original[t, :, 0, 2:5, 2 + t:5 + t] = 4 * (45 + t)
        labels[t, :, 2:5, 2 + t:5 + t] = 1
        pixels = original[t].astype(dtype)
        if mode == "automatic":
            pixels = (pixels // 4) * 257
        axes = "ZCYX"
        if t % 2:
            axes = "CZYX"
            pixels = pixels.transpose(1, 0, 2, 3)
        tifffile.imwrite(source / filename, pixels, photometric="minisblack", metadata={"axes": axes})

    expected = original if mode == "native" else (original // 4).astype(np.uint8)
    scale = 4 if mode == "native" else 1
    evaluated = []

    def evaluate(frame, **kwargs):
        assert frame.dtype == expected.dtype
        np.testing.assert_array_equal(frame, expected[len(evaluated)])
        evaluated.append(frame.shape)
        return ((frame[:, 0] > 40 * scale).astype(np.uint16),)

    args = {"name_format": "t{:04d}",
            "batch_size": 3, "batch_overlap": 1}
    options = {}
    if mode == "automatic":
        options["dtype"] = "uint8"
    elif mode == "rescale":
        options = {"dtype": "uint8", "intensity_range": (0, 1020)}
    args.update(options)
    times, channels = [4, 0, 1, 4], [1, 0, 1]
    selected = read_split_times(str(source), times, name_format="t{:04d}", channels=channels, **options)
    assert selected.dtype == expected.dtype
    np.testing.assert_array_equal(selected, expected[times][:, :, channels])

    opens, decodes = Counter(), Counter()
    open_tiff = tifffile.TiffFile.__init__
    decode_tiff = tifffile.TiffFile.asarray

    def record_open(tif, path, *args, **kwargs):
        opens[Path(path).name] += 1
        return open_tiff(tif, path, *args, **kwargs)

    def record_decode(tif, *args, **kwargs):
        decodes[tif.filename] += 1
        return decode_tiff(tif, *args, **kwargs)

    results = tmp_path / "results"
    with patch.object(os, "scandir", wraps=os.scandir) as scans, \
            patch.object(tifffile.TiffFile, "__init__", record_open), \
            patch.object(tifffile.TiffFile, "asarray", record_decode):
        tracker = cellSegTrack(str(source), str(results), analysis_channel=0, batch_args=args,
                               tracking_args={"distance_th": 7.5, "distance_th_units": "px",
                                              "z_th": 2, "z_th_units": "planes"},
                               segmentation_args={"method": "cellpose3D", "input_channels": [0, 1],
                                                  "model": SimpleNamespace(eval=evaluate)})
        assert decodes == {filenames[0]: 1}
        assert opens - decodes == Counter(filenames)
        tracker.run()
        assert len(evaluated) == len(expected)
        for index, raster in zip(range(10, 15), labels):
            np.testing.assert_array_equal(np.load(results / f"{index}.npy"), raster)

        tracker.load(batch_args={"batch_size": 4, "batch_overlap": 2})
        for batch, times in ((1, [2, 3, 4]), (0, [0, 1, 2, 3]), (1, [2, 3, 4])):
            tracker.set_batch(batch_number=batch, plotting=False)
            assert tracker.batch_times_list_global == times
            assert tracker.hyperstack.dtype == expected.dtype
            np.testing.assert_array_equal(tracker.hyperstack, expected[times])
        assert sum(call.args == (str(source),) for call in scans.call_args_list) == 1
        assert opens - decodes == Counter(filenames)

    reopened = cellSegTrack(str(source), str(results), batch_args=args)
    reopened.load()
    reopened.set_batch(batch_number=1, plotting=False)
    assert reopened.image_files == [str(source / name) for name in filenames]
    assert reopened.source_indices == [10, 11, 12, 13, 14]
    np.testing.assert_array_equal(reopened.hyperstack, expected[2:])


def test_single_movie_inspects_header_and_decodes_once(tmp_path):
    path = tmp_path / "movie.tiff"
    image = np.arange(480, dtype=np.uint16).reshape(5, 2, 1, 6, 8)
    tifffile.imwrite(path, image, photometric="minisblack", metadata={"axes": "TZCYX"})
    opens, decodes = [], []
    open_tiff = tifffile.TiffFile.__init__
    decode_tiff = tifffile.TiffFile.asarray

    def record_open(tif, path, *args, **kwargs):
        opens.append(path)
        return open_tiff(tif, path, *args, **kwargs)

    def record_decode(tif, *args, **kwargs):
        decodes.append(tif.filename)
        return decode_tiff(tif, *args, **kwargs)

    with patch.object(tifffile.TiffFile, "__init__", record_open), \
            patch.object(tifffile.TiffFile, "asarray", record_decode):
        tracker = cellSegTrack(str(path), str(tmp_path / "results"))
        assert len(opens) == 2
        assert len(decodes) == 1
        assert list(tracker.source_indices) == list(range(5))
        np.testing.assert_array_equal(tracker.hyperstack, image[:1])
        selected = read_split_times(str(path), [4, 0, 4])
        assert len(opens) == 3
        assert len(decodes) == 2
    assert selected.dtype == image.dtype
    np.testing.assert_array_equal(selected, image[[4, 0, 4]])
