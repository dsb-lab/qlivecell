from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack, separate_times_hyperstack
from qlivecell.celltrack.core.tools.cell_tools import nb_weighted_average
from qlivecell.celltrack.core.tools.save_tools import read_split_times


@pytest.mark.parametrize("dtype,bounds,pixels,expected", [
    ("uint8", None, [0, 1, 7, 127, 128, 255], [0, 1, 7, 127, 128, 255]),
    ("uint16", (0, 4095), [0, 16, 128, 2048, 4095, 65535], [0, 1, 8, 128, 255, 255]),
    ("int16", (-100, 100), [-32768, -100, -50, 0, 50, 32767], [0, 0, 64, 128, 191, 255]),
    ("uint32", (0, 4294967295), [0, 16777217, 2147483648, 3233857728, 4294967294, 4294967295],
     [0, 1, 128, 192, 255, 255]),
    ("float32", (0, 2), [-1, 0, 0.5, 1, 1.5, 3], [0, 0, 64, 128, 191, 255]),
    ("float64", (0, 510), [-1, np.nextafter(1, 0), 1, np.nextafter(1, 2), 3, 5, 509, 511],
     [0, 0, 0, 1, 2, 2, 254, 255]),
])
def test_uint8_conversion_matches_split_and_direct(tmp_path, dtype, bounds, pixels, expected):
    movie = tmp_path / "movie.tif"
    image = np.array([pixels, pixels[::-1]], dtype=dtype).reshape(2, 1, 1, 1, len(pixels))
    expected = np.array([expected, expected[::-1]], dtype=np.uint8).reshape(image.shape)
    tifffile.imwrite(movie, image, photometric="minisblack", metadata={"axes": "TZCYX"})
    original_file = movie.read_bytes()

    separate_times_hyperstack(str(tmp_path) + "/", movie.name)
    separate_times_hyperstack(
        str(tmp_path) + "/", movie.name, folder_name="converted",
        convert_to_8bit=True, intensity_range=bounds,
    )
    for source in (movie, tmp_path / "movie"):
        original, _ = read_split_times(str(source), [0, 1])
        np.testing.assert_array_equal(original, image)
        assert original.dtype == image.dtype

        converted, _ = read_split_times(str(source), [1, 0, 1],
                                        convert_to_8bit=True, intensity_range=bounds)
        np.testing.assert_array_equal(converted, expected[[1, 0, 1]])
        assert converted.dtype == np.uint8
    for convert in (False, True):
        converted, _ = read_split_times(str(tmp_path / "converted"), [0, 1],
                                        convert_to_8bit=convert)
        np.testing.assert_array_equal(converted, expected)
        assert converted.dtype == np.uint8
    assert movie.read_bytes() == original_file


def test_uint8_conversion_of_constant_and_equal_values(tmp_path):
    directory = tmp_path / "images"
    directory.mkdir()
    for t, dtype in enumerate((np.uint16, np.uint8)):
        image = np.full((2, 2, 5, 6), 100, dtype=dtype)
        tifffile.imwrite(directory / f"{t}.tif", image,
                         photometric="minisblack", metadata={"axes": "ZCYX"})
    for times in ([0], [1], [1, 0, 1]):
        actual, _ = read_split_times(str(directory), times, convert_to_8bit=True,
                                     intensity_range=(0, 200))
        np.testing.assert_array_equal(actual, np.full((len(times), 2, 2, 5, 6), 128))
    actual, _ = read_split_times(str(directory), [0, 1], channels=[False, True],
                                 convert_to_8bit=True, intensity_range=(0, 200))
    np.testing.assert_array_equal(actual, np.full((2, 2, 1, 5, 6), 128))
    actual, _ = read_split_times(str(directory), [1], convert_to_8bit=True)
    np.testing.assert_array_equal(actual, np.full((1, 2, 2, 5, 6), 100))


@pytest.mark.parametrize("bounds", [None, (2, 2), (3, 2), (0, np.inf), (np.nan, 2), (0,), "12"])
def test_uint8_requires_finite_increasing_range(tmp_path, bounds):
    movie = tmp_path / "movie.tif"
    tifffile.imwrite(movie, np.zeros((5, 6), dtype=np.float32), photometric="minisblack")
    with pytest.raises(ValueError, match="intensity_range"):
        separate_times_hyperstack(str(tmp_path) + "/", movie.name,
                                  convert_to_8bit=True, intensity_range=bounds)
    assert not (tmp_path / "movie").exists()
    with pytest.raises(ValueError, match="intensity_range"):
        read_split_times(str(movie), [0], convert_to_8bit=True, intensity_range=bounds)


def test_intensity_range_requires_converting(tmp_path):
    movie = tmp_path / "movie.tif"
    tifffile.imwrite(movie, np.ones((5, 6), dtype=np.uint16), photometric="minisblack")
    with pytest.raises(ValueError, match="intensity_range requires convert_to_8bit=True"):
        separate_times_hyperstack(str(tmp_path) + "/", movie.name, intensity_range=(0, 4095))
    assert not (tmp_path / "movie").exists()
    with pytest.raises(ValueError, match="intensity_range requires convert_to_8bit=True"):
        read_split_times(str(movie), [0], intensity_range=(0, 4095))
    with pytest.raises(ValueError, match="intensity_range requires convert_to_8bit=True"):
        cellSegTrack(str(movie), str(tmp_path / "results"),
                     batch_args={"intensity_range": (0, 4095)})


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_uint8_rejects_intensities_above_integer_conversion_precision(tmp_path, dtype):
    movie = tmp_path / "movie.tif"
    base = 2**53
    image = np.array([[base, base + 1, base + 2, base + 3, base + 4]], dtype=dtype)
    tifffile.imwrite(movie, image, photometric="minisblack")
    original, _ = read_split_times(str(movie), [0])
    assert original.dtype == image.dtype
    np.testing.assert_array_equal(original[0, 0, 0], image)
    with pytest.raises(ValueError, match="integers up to 32 bits"):
        read_split_times(str(movie), [0], convert_to_8bit=True, intensity_range=(base, base + 4))


def test_uint8_rejects_nonfinite_in_later_frame(tmp_path):
    movie = tmp_path / "movie.tif"
    image = np.ones((2, 5, 6), dtype=np.float32)
    image[1, 2, 3] = np.nan
    tifffile.imwrite(movie, image, photometric="minisblack", metadata={"axes": "TYX"})
    with pytest.raises(ValueError, match="non-finite"):
        separate_times_hyperstack(str(tmp_path) + "/", movie.name,
                                  convert_to_8bit=True, intensity_range=(0, 10))
    assert not (tmp_path / "movie").exists()
    with pytest.raises(ValueError, match="non-finite"):
        read_split_times(str(movie), [1], convert_to_8bit=True, intensity_range=(0, 10))
    original, _ = read_split_times(str(movie), [0, 1])
    np.testing.assert_array_equal(original[:, 0, 0], image)


@pytest.mark.parametrize("kind,batch_size,overlap", [
    ("movie", 5, 1), ("movie", 3, 1), ("directory", 3, 2), ("converted", 3, 1),
])
def test_uint8_uses_same_pixels_through_batches(tmp_path, kind, batch_size, overlap):
    movie = tmp_path / "source.tif"
    image = np.empty((5, 2, 2, 7, 9), dtype=np.uint16)
    expected = np.empty(image.shape, dtype=np.uint8)
    for t in range(5):
        image[t, :, 0] = 4 * (10 + 3 * t)
        image[t, :, 1] = 4 * (130 - 5 * t)
        image[t, 1, 1, 4, 4] = 4 * 212
        expected[t, :, 0] = 10 + 3 * t
        expected[t, :, 1] = 130 - 5 * t
        expected[t, 1, 1, 4, 4] = 212
    tifffile.imwrite(movie, image, photometric="minisblack", metadata={"axes": "TZCYX"})
    source = movie
    conversion = {"convert_to_8bit": True, "intensity_range": (0, 1020)}
    if kind == "directory":
        source = tmp_path / "directory"
        separate_times_hyperstack(str(tmp_path) + "/", movie.name, folder_name=source.name)
    elif kind == "converted":
        source = tmp_path / "converted"
        separate_times_hyperstack(str(tmp_path) + "/", movie.name,
                                  folder_name=source.name, **conversion)
        conversion = {"convert_to_8bit": True}

    times, channels = [4, 0, 4], [1, 0, 1]
    selected, _ = read_split_times(str(source), times, channels=channels, **conversion)
    np.testing.assert_array_equal(selected, expected[times][:, :, channels])
    if kind == "movie":
        selected, _ = read_split_times(str(source), [False, True, True, False, False],
                                       channels=[False, True], **conversion)
        np.testing.assert_array_equal(selected, expected[1:3, :, 1:2])

    labels = np.zeros((2, 7, 9), dtype=np.uint16)
    labels[:, 2:5, 3:6] = 1
    calls = []

    def evaluate(frame, **kwargs):
        calls.append(frame.copy())
        return (labels,)

    tracker = cellSegTrack(str(source), str(tmp_path / "results"), channels=[1],
                           segmentation_args={"method": "cellpose3D",
                                              "model": SimpleNamespace(eval=evaluate)},
                           batch_args=dict(conversion, batch_size=batch_size,
                                           batch_overlap=overlap))
    np.testing.assert_array_equal(tracker.hyperstack, expected[:1, :, 1:2])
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
        tracker.load(load_ct_info=False, batch_args={"convert_to_8bit": False})


def test_uint8_clipping_changes_weighted_center(tmp_path):
    movie = tmp_path / "movie.tif"
    image = np.array([[1, 4]], dtype=np.uint16)
    tifffile.imwrite(movie, image, photometric="minisblack")
    for args, weights, center in (
        ({}, [1, 4], 4 / 5),
        ({"convert_to_8bit": True, "intensity_range": (0, 2)}, [128, 255], 255 / 383),
    ):
        pixels, _ = read_split_times(str(movie), [0], **args)
        np.testing.assert_array_equal(pixels.ravel(), weights)
        assert nb_weighted_average(np.array([0, 1]), pixels.ravel()) == pytest.approx(center)
