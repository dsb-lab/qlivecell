from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.tools.input_tools import tif_reader_5D
from qlivecell.celltrack.core.tools.save_tools import read_split_times
from test_cell_discontinuities import check_caches


CANONICAL = "TZCYX"
AXIS_CASES = {
    "shaped": ("YX", "ZYX", "TYX", "CYX", "TZYX", "TCYX", "ZCYX", "CZYX",
               "TZCYX", "TCZYX", "ZTCYX", "XY"),
    "imagej": ("YX", "ZYX", "TYX", "CYX", "TZYX", "TCYX", "ZCYX", "TZCYX"),
    "ome": ("YX", "TYX", "TCYX", "CZYX", "TZCYX", "TCZYX", "ZTCYX"),
}


def marked_image(shape):
    t, z, c, y, x = np.indices(shape, dtype=np.uint16)
    return 10000 * t + 1000 * z + 100 * c + 10 * y + x


def stored_image(expected, axes):
    kept = [axis for axis in CANONICAL if axis in axes]
    image = expected[tuple(slice(None) if axis in axes else 0 for axis in CANONICAL)]
    return image.transpose([kept.index(axis) for axis in axes])


def write_axes(path, image, axes, kind):
    tifffile.imwrite(path, image, photometric="minisblack", metadata={"axes": axes},
                     imagej=kind == "imagej", ome=kind == "ome")


@pytest.mark.parametrize("kind, axes", [(kind, axes) for kind, choices in AXIS_CASES.items()
                                        for axes in choices])
def test_declared_axes_preserve_pixels(tmp_path, kind, axes):
    sizes = dict(T=2, Z=3, C=4, Y=5, X=6)
    expected = marked_image([sizes[axis] if axis in axes else 1 for axis in CANONICAL])
    path = tmp_path / "image.tif"
    write_axes(path, stored_image(expected, axes), axes, kind)
    actual, _ = tif_reader_5D(path)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("kind, axes, shape, dtype", [
    ("ome", "TCZYX", (2, 3, 3, 5, 6), np.float32),
    ("ome", "ZTCYX", (3, 3, 2, 5, 6), np.int16),
    ("imagej", "TZCYX", (1, 3, 1, 1, 6), np.uint16),
    ("imagej", "TZCYX", (2, 1, 4, 5, 6), np.uint16),
    ("shaped", "TCZYX", (2, 1, 3, 5, 6), np.uint16),
    ("ome", "TCZYX", (2, 1, 3, 5, 6), np.uint16),
])
def test_equal_lengths_and_singleton_axes(tmp_path, kind, axes, shape, dtype):
    expected = marked_image(shape).astype(dtype)
    if dtype == np.float32:
        expected = expected * np.float32(0.125) - np.float32(1.75)
    path = tmp_path / "image.tif"
    write_axes(path, stored_image(expected, axes), axes, kind)
    actual, _ = tif_reader_5D(path)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("volumetric", [False, True])
def test_axes_known_from_plain_tiff_page(tmp_path, volumetric):
    expected = marked_image((1, 3 if volumetric else 1, 1, 5, 6))
    image = expected[0, :, 0] if volumetric else expected[0, 0, 0]
    path = tmp_path / "image.tif"
    tifffile.imwrite(path, image, photometric="minisblack", metadata=None, volumetric=volumetric)
    actual, _ = tif_reader_5D(path)
    np.testing.assert_array_equal(actual, expected)


def assert_rejected(path, match, **kwargs):
    decode = tifffile.TiffFile.asarray
    with patch.object(tifffile.TiffFile, "asarray", autospec=True, side_effect=decode) as read:
        with pytest.raises(ValueError, match=match):
            tif_reader_5D(path, **kwargs)
        read.assert_not_called()


@pytest.mark.parametrize("metadata, shape", [(None, (3, 5, 6)), ({}, (2, 3, 5, 6))])
def test_unidentified_stack_requires_axes(tmp_path, metadata, shape):
    path = tmp_path / "image.tif"
    image = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    tifffile.imwrite(path, image, metadata=metadata, photometric="minisblack")
    assert_rejected(path, "ambiguous TIFF axes")


@pytest.mark.parametrize("axes", ["TYX", "ZYX", "CYX", "TCYX"])
def test_explicit_axes_resolve_unidentified_stack(tmp_path, axes):
    sizes = dict(T=2, Z=3, C=4, Y=5, X=6)
    expected = marked_image([sizes[axis] if axis in axes else 1 for axis in CANONICAL])
    path = tmp_path / "image.tif"
    tifffile.imwrite(path, stored_image(expected, axes), metadata={}, photometric="minisblack")
    actual, _ = tif_reader_5D(path, axes=axes)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("axes", ["YX", "YYX", "YXC", "SYX"])
def test_invalid_or_conflicting_axes_rejected(tmp_path, axes):
    path = tmp_path / "image.tif"
    tifffile.imwrite(path, np.zeros((3, 5, 6), dtype=np.uint16), photometric="minisblack")
    match = "conflict with TIFF axes" if axes == "YXC" else "invalid axes"
    assert_rejected(path, match, axes=axes)


def test_axes_cannot_override_declared_time(tmp_path):
    path = tmp_path / "image.tif"
    write_axes(path, np.zeros((3, 5, 6), dtype=np.uint16), "TYX", "shaped")
    assert_rejected(path, "conflict with TIFF axes", axes="ZYX")


@pytest.mark.parametrize("kind", ["rgb", "position", "multiple"])
def test_unsupported_image_series_rejected(tmp_path, kind):
    path = tmp_path / "image.tif"
    if kind == "rgb":
        tifffile.imwrite(path, np.zeros((5, 6, 3), dtype=np.uint8), photometric="rgb")
    elif kind == "position":
        write_axes(path, np.zeros((2, 5, 6), dtype=np.uint16), "PYX", "shaped")
    else:
        with tifffile.TiffWriter(path) as writer:
            writer.write(np.zeros((5, 6), dtype=np.uint16))
            writer.write(np.zeros((8, 9), dtype=np.uint16))
    assert_rejected(path, "expected one TIFF image series" if kind == "multiple" else "unsupported TIFF axes")


@pytest.mark.parametrize("order", ["zct", "unknown"])
def test_imagej_declared_plane_order(tmp_path, order):
    path = tmp_path / "image.tif"
    expected = marked_image((2, 3, 4, 5, 6))
    planes = stored_image(expected, "TCZYX").reshape(24, 5, 6)
    description = f"ImageJ=1.53\nimages=24\nchannels=4\nslices=3\nframes=2\norder={order}\nhyperstack=true\n"
    tifffile.imwrite(path, planes, photometric="minisblack", metadata=None, description=description)
    if order == "unknown":
        assert_rejected(path, "unsupported ImageJ axis order")
    else:
        actual, _ = tif_reader_5D(path)
        np.testing.assert_array_equal(actual, expected)


def test_axis_normalization_shares_decoded_memory(tmp_path):
    path = tmp_path / "image.tif"
    expected = marked_image((1, 3, 4, 5, 6))
    write_axes(path, stored_image(expected, "CZYX"), "CZYX", "shaped")
    decoded = []
    decode = tifffile.TiffFile.asarray

    def capture(tif, *args, **kwargs):
        pixels = decode(tif, *args, **kwargs)
        decoded.append(pixels)
        return pixels

    with patch.object(tifffile.TiffFile, "asarray", capture):
        actual, _ = tif_reader_5D(path)
    assert len(decoded) == 1
    assert np.shares_memory(actual, decoded[0])
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("kind", ["ome", "directory", "unlabeled", "unlabeled-directory"])
def test_axis_normalization_reaches_segmentation_tracking_and_batches(tmp_path, kind):
    expected = marked_image((4, 2, 2, 7, 9))
    batch_args = {"batch_size": 3}
    if kind in ("directory", "unlabeled-directory"):
        source = tmp_path / "images"
        source.mkdir()
        for t, frame in enumerate(expected):
            path = source / f"{t}.tif"
            if kind == "directory":
                write_axes(path, frame.transpose(1, 0, 2, 3), "CZYX", "ome")
            else:
                tifffile.imwrite(path, frame, photometric="minisblack", metadata={})
        if kind == "unlabeled-directory":
            batch_args["axes"] = "ZCYX"
            with pytest.raises(ValueError, match="invalid axes"):
                read_split_times(str(source), [0], axes="TZCYX")
    else:
        source = tmp_path / "image.tif"
        image = stored_image(expected, "TCZYX")
        if kind == "ome":
            write_axes(source, image, "TCZYX", kind)
        else:
            tifffile.imwrite(source, image, photometric="minisblack", metadata={})
            batch_args["axes"] = "TCZYX"

    times = [3, 0, 3]
    channels = [1, 0]
    read_args = {"axes": batch_args["axes"]} if "axes" in batch_args else {}
    images = read_split_times(str(source), times, channels=channels, **read_args)
    assert images.dtype == expected.dtype
    np.testing.assert_array_equal(images, expected[times][:, :, channels])

    calls = []
    labels = np.zeros(expected.shape[1:2] + expected.shape[3:], dtype=np.uint16)
    labels[:, 2:5, 3:6] = 1

    def evaluate(image, **kwargs):
        calls.append(image.copy())
        return (labels,)

    tracker = cellSegTrack(str(source), str(tmp_path / "results"), analysis_channel=1,
                           segmentation_args={"method": "cellpose3D", "input_channels": [0, 1],
                                              "model": SimpleNamespace(eval=evaluate)},
                           tracking_args={"distance_th": 7.5, "distance_th_units": "px",
                                          "z_th": 2, "z_th_units": "planes"},
                           batch_args=batch_args)
    assert tracker.total_times == 4
    np.testing.assert_array_equal(tracker.hyperstack, expected[:1])
    if "axes" in batch_args:
        with pytest.raises(ValueError, match="when constructing"):
            tracker.load(load_ct_info=False, batch_args={"axes": "TZCYX"})
    tracker.cell_segmentation()
    np.testing.assert_array_equal(calls, expected)
    tracker.cell_tracking()
    for t in range(4):
        np.testing.assert_array_equal(np.load(tmp_path / "results" / f"{t}.npy"), labels)
    tracker.load(load_ct_info=False, batch_args={"batch_size": 3})
    tracker.set_batch(batch_number=1)
    assert tracker.batch_times_list_global == [2, 3]
    np.testing.assert_array_equal(tracker.hyperstack, expected[2:])
    cell, = tracker.jitcells
    assert list(cell.times) == [0, 1]
    check_caches(tracker.jitcells, expected[2:, :, 1], "weighted_centroid")
