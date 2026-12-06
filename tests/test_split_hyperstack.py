import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack, separate_times_hyperstack
from qlivecell.celltrack.core.tools.save_tools import read_split_times, save_CT_info


PIXELS = {
    "uint8": [0, 127, 254, 255],
    "uint16": [255, 256, 511, 65535],
    "uint32": [255, 65536, 16777217, 4294967295],
    "int16": [-32768, -1, 255, 32767],
    "float32": [-2.375, 0.25, 1.75, 256.125],
    "float64": [-1.125000000000003, 1.0000000000000002, 256.12500000000006, 1e100],
}


@pytest.mark.parametrize("dtype", PIXELS)
@pytest.mark.parametrize("axes", ["TYX", "TCYX", "TZYX", "TCZYX", "YX"])
def test_split_preserves_native_movie(tmp_path, dtype, axes):
    sizes = dict(T=3, Z=2, C=2, Y=3, X=4)
    shape = tuple(sizes[axis] if axis in axes else 1 for axis in "TZCYX")
    expected = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
    expected[0, 0, 0, 0] = PIXELS[dtype]
    if axes == "TYX":
        image = expected[:, 0, 0]
    elif axes == "TCYX":
        image = expected[:, 0]
    elif axes == "TZYX":
        image = expected[:, :, 0]
    elif axes == "TCZYX":
        image = expected.transpose(0, 2, 1, 3, 4)
    else:
        image = expected[0, 0, 0]

    imagej = dtype in ("uint8", "uint16", "int16", "float32")
    movie = tmp_path / "movie.tif"
    tifffile.imwrite(
        movie, image, imagej=imagej and axes != "TCZYX", ome=axes == "TCZYX",
        photometric="minisblack", metadata={"axes": axes},
    )
    times = list(range(shape[0]))
    direct, _ = read_split_times(str(movie), times)
    assert direct.dtype == expected.dtype
    np.testing.assert_array_equal(direct, expected)

    separate_times_hyperstack(str(tmp_path) + "/", movie.name)
    split = tmp_path / "movie"
    actual, _ = read_split_times(str(split), times)
    np.testing.assert_array_equal(actual, direct)
    assert actual.dtype == direct.dtype
    for t in times:
        with tifffile.TiffFile(split / f"{t}.tif") as tif:
            assert tif.is_imagej == imagej
            assert tif.is_imagej or tif.shaped_metadata[0]["axes"] == "ZCYX"

    times = [times[-1], 0, times[-1]]
    channels = list(reversed(range(shape[2])))
    if len(channels) > 1:
        channels = [channels[0], channels[-1], channels[0]]
    actual, _ = read_split_times(str(split), times, channels=channels)
    direct, _ = read_split_times(str(movie), times, channels=channels)
    assert actual.dtype == direct.dtype
    np.testing.assert_array_equal(actual, expected[times][:, :, channels])
    np.testing.assert_array_equal(actual, direct)


@pytest.mark.parametrize("shape,imagej", [
    ((2, 2, 2, 5, 1), False),
    ((2, 2, 2, 1, 5), True),
    ((1, 1, 1, 1, 1), True),
])
def test_split_singleton_spatial_dimensions(tmp_path, shape, imagej):
    movie = tmp_path / "movie.tif"
    image = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    tifffile.imwrite(movie, image, photometric="minisblack", metadata={"axes": "TZCYX"})
    separate_times_hyperstack(str(tmp_path) + "/", movie.name)
    split = tmp_path / "movie"
    actual, _ = read_split_times(str(split), range(shape[0]))
    np.testing.assert_array_equal(actual, image)
    assert actual.dtype == image.dtype
    with tifffile.TiffFile(split / "0.tif") as tif:
        assert tif.is_imagej == imagej
        assert len(tif.pages) == shape[1] * shape[2]
        for page, plane in zip(tif.pages, image[0].reshape(-1, *shape[-2:])):
            np.testing.assert_array_equal(page.asarray(), plane)


def test_split_uses_declared_input_axes(tmp_path):
    movie = tmp_path / "movie.tif"
    image = np.arange(60, dtype=np.uint32).reshape(2, 5, 6) + 2**24
    tifffile.imwrite(movie, image, photometric="minisblack", metadata={})
    with pytest.raises(ValueError, match="ambiguous TIFF axes"):
        separate_times_hyperstack(str(tmp_path) + "/", movie.name)
    split = tmp_path / "movie"
    assert not split.exists()
    separate_times_hyperstack(str(tmp_path) + "/", movie.name, axes="TYX")
    actual, _ = read_split_times(str(split), [0, 1])
    np.testing.assert_array_equal(actual[:, 0, 0], image)
    assert actual.dtype == image.dtype


@pytest.mark.parametrize("folder", [".", "alias"])
def test_split_rejects_output_that_aliases_source(tmp_path, folder):
    movie = tmp_path / "0.tif"
    pixels = np.full((2, 3), 1020, dtype=np.uint16)
    tifffile.imwrite(movie, pixels, photometric="minisblack")
    original = movie.read_bytes()
    if folder == "alias":
        (tmp_path / folder).mkdir()
        (tmp_path / folder / movie.name).hardlink_to(movie)
    with pytest.raises(ValueError, match="overwrite the source"):
        separate_times_hyperstack(str(tmp_path) + "/", movie.name, folder_name=folder,
                                  dtype="uint8", intensity_range=(0, 1020))
    assert movie.read_bytes() == original


@pytest.mark.parametrize("dtype", [np.uint16, np.float64])
def test_split_movie_reloads_in_batches(tmp_path, dtype):
    shape = (4, 2, 2, 7, 9)
    image = (np.arange(np.prod(shape)) + 500).astype(dtype).reshape(shape)
    if dtype == np.float64:
        image += 2**-20
    movie = tmp_path / "movie.tif"
    tifffile.imwrite(movie, image, photometric="minisblack", metadata={"axes": "TZCYX"})
    separate_times_hyperstack(str(tmp_path) + "/", movie.name)
    split = tmp_path / "movie"

    for source in (movie, split):
        results = tmp_path / (source.name + "-results")
        results.mkdir()
        labels = np.zeros((2, 7, 9), dtype=np.uint16)
        labels[:, 2:5, 3:6] = 1
        for t in range(4):
            np.save(results / f"{t}.npy", labels)

        tracker = cellSegTrack(str(source), str(results), channels=[1],
                               batch_args={"batch_size": 3, "batch_overlap": 1})
        assert tracker.total_times == 4
        np.testing.assert_array_equal(tracker.hyperstack, image[:1, :, 1:2])
        assert tracker.hyperstack.dtype == image.dtype
        save_CT_info(tracker.CT_info, tracker.path_to_save)
        tracker.load(load_ct_info=False)
        tracker.set_batch(batch_number=1, plotting=False)
        assert tracker.batch_times_list_global == [2, 3]
        np.testing.assert_array_equal(tracker.hyperstack, image[2:])
        assert tracker.hyperstack.dtype == image.dtype
