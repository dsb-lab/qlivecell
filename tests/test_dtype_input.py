from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack, separate_times_hyperstack
from qlivecell.celltrack.core.tools import input_tools
from qlivecell.celltrack.core.tools.cell_tools import nb_weighted_average
from qlivecell.celltrack.core.tools.save_tools import read_split_times


@pytest.mark.parametrize("source_dtype,target,bounds,pixels,expected", [
    ("uint8", "uint8", None, [0, 1, 7, 127, 128, 255], [0, 1, 7, 127, 128, 255]),
    ("uint16", "uint8", None, [0, 128, 129, 257, 32767, 32768, 65535], [0, 0, 1, 1, 127, 128, 255]),
    ("uint16", "uint8", None, [10, 11, 15, 20], [0, 0, 0, 0]),
    ("uint32", "uint16", None, [0, 32768, 32769, 65537, 2147483647, 2147483648, 4294967295],
     [0, 0, 1, 1, 32767, 32768, 65535]),
    ("uint8", "uint16", None, [0, 1, 127, 128, 255], [0, 257, 32639, 32896, 65535]),
    ("uint16", "uint8", (0, 4095), [0, 16, 128, 2048, 4095, 65535], [0, 1, 8, 128, 255, 255]),
    ("int16", "uint8", (-100, 100), [-32768, -100, -50, 0, 50, 32767], [0, 0, 64, 128, 191, 255]),
    ("uint32", "uint8", (0, 4294967295), [0, 16777217, 2147483648, 3233857728, 4294967294, 4294967295],
     [0, 1, 128, 192, 255, 255]),
    ("float32", "uint8", (0, 2), [-1, 0, 0.5, 1, 1.5, 3], [0, 0, 64, 128, 191, 255]),
    ("float64", "uint8", (0, 510), [-1, np.nextafter(1., 0.), 1, np.nextafter(1., 2.), 3, 5, 509, 511],
     [0, 0, 0, 1, 2, 2, 254, 255]),
    ("float64", "uint16", (0, 1e-323), [0, 5e-324, 1e-323], [0, 32768, 65535]),
    ("float64", "uint16", (-1e308, 0), [-1e308, -5e307, 0, 1e308], [0, 32768, 65535, 65535]),
    ("uint16", "uint16", (1, 5), [0, 1, 2, 3, 4, 5], [0, 0, 16384, 32768, 49151, 65535]),
])
def test_dtype_conversion_matches_split_and_direct(tmp_path, source_dtype, target, bounds, pixels, expected):
    movie = tmp_path / "movie.tif"
    image = np.array([pixels, pixels[::-1]], dtype=source_dtype).reshape(2, 1, 1, 1, len(pixels))
    expected = np.array([expected, expected[::-1]], dtype=target).reshape(image.shape)
    tifffile.imwrite(movie, image, photometric="minisblack", metadata={"axes": "TZCYX"})
    original_file = movie.read_bytes()

    separate_times_hyperstack(str(tmp_path) + "/", movie.name)
    source_files = sorted((tmp_path / "movie").glob("*.tif"))
    originals = [file.read_bytes() for file in source_files]
    options = {"dtype": target, "intensity_range": bounds}
    separate_times_hyperstack(str(tmp_path) + "/", movie.name, folder_name="converted", **options)

    for source in (movie, tmp_path / "movie"):
        original = read_split_times(str(source), [0, 1])
        np.testing.assert_array_equal(original, image)
        assert original.dtype == image.dtype
        converted = read_split_times(str(source), [1, 0, 1], **options)
        np.testing.assert_array_equal(converted, expected[[1, 0, 1]])
        assert converted.dtype == expected.dtype
    for t, file in enumerate(sorted((tmp_path / "converted").glob("*.tif"))):
        with tifffile.TiffFile(file) as tif:
            assert tif.series[0].kind == "ome"
            page = tif.pages[0]
            assert page.shape == image.shape[-2:]
            assert page.dtype == expected.dtype
            np.testing.assert_array_equal(page.asarray(), expected[t, 0, 0])
    assert movie.read_bytes() == original_file
    assert [file.read_bytes() for file in source_files] == originals


def test_uint8_conversion_of_constant_and_equal_values(tmp_path):
    directory = tmp_path / "images"
    directory.mkdir()
    for t, dtype in enumerate((np.uint16, np.uint8)):
        image = np.full((2, 2, 5, 6), 100, dtype=dtype)
        tifffile.imwrite(directory / f"{t}.tif", image,
                         photometric="minisblack", metadata={"axes": "ZCYX"})
    for times in ([0], [1], [1, 0, 1]):
        actual = read_split_times(str(directory), times, dtype="uint8",
                                     intensity_range=(0, 200))
        np.testing.assert_array_equal(actual, np.full((len(times), 2, 2, 5, 6), 128))
    actual = read_split_times(str(directory), [0, 1], channels=[False, True],
                                 dtype="uint8", intensity_range=(0, 200))
    np.testing.assert_array_equal(actual, np.full((2, 2, 1, 5, 6), 128))
    with patch.object(tifffile.TiffFile, "asarray", side_effect=AssertionError("decoded a TIFF")):
        with pytest.raises(ValueError, match="expected dtype uint16, found uint8"):
            read_split_times(str(directory), [0], dtype="uint8")


@pytest.mark.parametrize("bounds", [(2, 2), (3, 2), (0, np.inf), (np.nan, 2), (0,), "12",
                                     (-1e308, 1e308), (0, 1e-400)])
def test_uint8_requires_finite_increasing_range(tmp_path, bounds):
    movie = tmp_path / "movie.tif"
    tifffile.imwrite(movie, np.zeros((5, 6), dtype=np.float32), photometric="minisblack")
    with pytest.raises(ValueError, match="intensity_range"):
        separate_times_hyperstack(str(tmp_path) + "/", movie.name,
                                  dtype="uint8", intensity_range=bounds)
    assert not (tmp_path / "movie").exists()
    with pytest.raises(ValueError, match="intensity_range"):
        read_split_times(str(movie), [0], dtype="uint8", intensity_range=bounds)


def test_intensity_range_requires_converting(tmp_path):
    movie = tmp_path / "movie.tif"
    tifffile.imwrite(movie, np.ones((5, 6), dtype=np.uint16), photometric="minisblack")
    with pytest.raises(ValueError, match="intensity_range requires a target dtype"):
        separate_times_hyperstack(str(tmp_path) + "/", movie.name, intensity_range=(0, 4095))
    assert not (tmp_path / "movie").exists()
    with pytest.raises(ValueError, match="intensity_range requires a target dtype"):
        read_split_times(str(movie), [0], intensity_range=(0, 4095))
    with pytest.raises(ValueError, match="intensity_range requires a target dtype"):
        cellSegTrack(str(movie), str(tmp_path / "results"),
                     batch_args={"intensity_range": (0, 4095)})


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_uint8_rescaling_rejects_64_bit_integer_sources(tmp_path, dtype):
    movie = tmp_path / "movie.tif"
    base = 2**53
    image = np.array([[base, base + 1, base + 2, base + 3, base + 4]], dtype=dtype)
    tifffile.imwrite(movie, image, photometric="minisblack")
    original = read_split_times(str(movie), [0])
    assert original.dtype == image.dtype
    np.testing.assert_array_equal(original[0, 0, 0], image)
    for bounds in (None, (base, base + 4)):
        with pytest.raises(ValueError, match="cannot rescale TIFF pixels of dtype"):
            read_split_times(str(movie), [0], dtype="uint8", intensity_range=bounds)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_uint8_rejects_nonfinite_in_later_frame(tmp_path, value):
    movie = tmp_path / "movie.tif"
    image = np.ones((2, 1, 2, 5, 6), dtype=np.float32)
    image[1, 0, 1, 2, 3] = value
    tifffile.imwrite(movie, image, photometric="minisblack", metadata={"axes": "TZCYX"})
    with pytest.raises(ValueError, match="non-finite"):
        separate_times_hyperstack(str(tmp_path) + "/", movie.name,
                                  dtype="uint8", intensity_range=(0, 10))
    assert not (tmp_path / "movie").exists()
    with pytest.raises(ValueError, match="non-finite"):
        read_split_times(str(movie), [1], dtype="uint8", intensity_range=(0, 10))
    separate_times_hyperstack(str(tmp_path) + "/", movie.name)
    for source in (movie, tmp_path / "movie"):
        original = read_split_times(str(source), [0, 1])
        np.testing.assert_array_equal(original, image)
        for times, channels in (([0], [1]), ([1], [0])):
            selected = read_split_times(str(source), times, channels=channels,
                                           dtype="uint8", intensity_range=(0, 10))
            np.testing.assert_array_equal(selected, np.full((1, 1, 1, 5, 6), 26))
        with pytest.raises(ValueError, match="non-finite"):
            read_split_times(str(source), [1], channels=[1], dtype="uint8", intensity_range=(0, 10))


@pytest.mark.parametrize("bounds,multiplier", [(None, 257), ((0, 1020), 4)])
@pytest.mark.parametrize("kind,batch_size,overlap", [
    ("movie", 5, 1), ("movie", 3, 1), ("directory", 3, 2), ("converted", 3, 1),
])
def test_uint8_uses_same_pixels_through_batches(tmp_path, kind, batch_size, overlap, bounds, multiplier):
    movie = tmp_path / "source.tif"
    image = np.empty((5, 2, 2, 7, 9), dtype=np.uint16)
    expected = np.empty(image.shape, dtype=np.uint8)
    for t in range(5):
        image[t, :, 0] = multiplier * (10 + 3 * t)
        image[t, :, 1] = multiplier * (130 - 5 * t)
        image[t, 1, 1, 4, 4] = multiplier * 212
        expected[t, :, 0] = 10 + 3 * t
        expected[t, :, 1] = 130 - 5 * t
        expected[t, 1, 1, 4, 4] = 212
    tifffile.imwrite(movie, image, photometric="minisblack", metadata={"axes": "TZCYX"})
    source = movie
    conversion = {"dtype": "uint8", "intensity_range": bounds}
    if kind == "directory":
        source = tmp_path / "directory"
        separate_times_hyperstack(str(tmp_path) + "/", movie.name, folder_name=source.name)
    elif kind == "converted":
        source = tmp_path / "converted"
        separate_times_hyperstack(str(tmp_path) + "/", movie.name,
                                  folder_name=source.name, **conversion)
        conversion = {"dtype": "uint8"}

    times, channels = [4, 0, 4], [1, 0, 1]
    selected = read_split_times(str(source), times, channels=channels, **conversion)
    np.testing.assert_array_equal(selected, expected[times][:, :, channels])
    if kind == "movie":
        selected = read_split_times(str(source), [False, True, True, False, False],
                                       channels=[False, True], **conversion)
        np.testing.assert_array_equal(selected, expected[1:3, :, 1:2])

    labels = np.zeros((2, 7, 9), dtype=np.uint16)
    labels[:, 2:5, 3:6] = 1
    calls = []

    def evaluate(frame, **kwargs):
        calls.append(frame.copy())
        return (labels,)

    tracker = cellSegTrack(str(source), str(tmp_path / "results"), analysis_channel=1,
                           segmentation_args={"method": "cellpose3D", "input_channels": [0, 1],
                                              "model": SimpleNamespace(eval=evaluate)},
                           tracking_args={"distance_th": 7.5, "distance_th_units": "px",
                                          "z_th": 2, "z_th_units": "planes"},
                           batch_args=dict(conversion, batch_size=batch_size,
                                           batch_overlap=overlap))
    np.testing.assert_array_equal(tracker.hyperstack, expected[:1])
    tracker.cell_segmentation()
    np.testing.assert_array_equal(calls, expected)
    tracker.cell_tracking()
    tracker.load(load_ct_info=False, batch_args={"batch_size": batch_size,
                                                 "batch_overlap": overlap})
    assert tracker.hyperstack.dtype == np.uint8
    for b in reversed(range(tracker.batch_rounds)):
        tracker.set_batch(batch_number=b, plotting=False)
        np.testing.assert_array_equal(tracker.hyperstack, expected[tracker.batch_times_list_global])
    if batch_size < len(image):
        tracker.set_batch(batch_number=1, plotting=False)
        np.testing.assert_array_equal(tracker.hyperstack, expected[tracker.batch_times_list_global])
    with pytest.raises(ValueError, match="when constructing"):
        tracker.load(load_ct_info=False, batch_args={"dtype": None})


def test_uint8_clipping_changes_weighted_center(tmp_path):
    movie = tmp_path / "movie.tif"
    image = np.array([[1, 4]], dtype=np.uint16)
    tifffile.imwrite(movie, image, photometric="minisblack")
    for args, weights, center in (
        ({}, [1, 4], 4 / 5),
        ({"dtype": "uint8", "intensity_range": (0, 2)}, [128, 255], 255 / 383),
    ):
        pixels = read_split_times(str(movie), [0], **args)
        np.testing.assert_array_equal(pixels.ravel(), weights)
        assert nb_weighted_average(np.array([0, 1]), pixels.ravel()) == pytest.approx(center)


@pytest.mark.parametrize("dtype", ["int16", "float32", "float64"])
def test_automatic_conversion_requires_unsigned_source(tmp_path, dtype):
    movie = tmp_path / "movie.tif"
    tifffile.imwrite(movie, np.zeros((3, 4), dtype=dtype), photometric="minisblack")
    with pytest.raises(ValueError, match="set intensity_range"):
        read_split_times(str(movie), [0], dtype="uint8")
    with pytest.raises(ValueError, match="set intensity_range"):
        separate_times_hyperstack(str(tmp_path) + "/", movie.name, dtype="uint16")


def test_same_dtype_load_and_split_skip_conversion(tmp_path):
    movie = tmp_path / "movie.tif"
    image = np.array([[0, 1, 128, 4095, 65535]], dtype=np.uint16)
    tifffile.imwrite(movie, image, photometric="minisblack")
    with patch.object(input_tools, "_rescale_image", side_effect=AssertionError("scaled pixels")):
        direct = read_split_times(str(movie), [0], dtype=np.uint16)
        separate_times_hyperstack(str(tmp_path) + "/", movie.name, dtype=np.uint16)
        split = read_split_times(str(tmp_path / "movie"), [0], dtype=np.uint16)
    for loaded in (direct, split):
        assert loaded.dtype == np.uint16
        np.testing.assert_array_equal(loaded[0, 0, 0], image)


@pytest.mark.parametrize("dtype", ["invalid", "int16", "uint32", "float32", "float64"])
def test_dtype_parameter_errors_precede_loading(tmp_path, dtype):
    with pytest.raises(ValueError, match="Unsupported image dtype"):
        read_split_times(str(tmp_path / "missing.tif"), [0], dtype=dtype)
    with pytest.raises(ValueError, match="Unsupported image dtype"):
        separate_times_hyperstack(str(tmp_path) + "/", "missing.tif", dtype=dtype)
