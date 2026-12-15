from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack, separate_times_hyperstack, tif_reader_5D
from qlivecell.celltrack.core.tools.input_tools import resolve_image_files
from qlivecell.celltrack.core.tools.save_tools import read_split_times, save_metadata


PIXELS = {
    "uint8": [0, 127, 254, 255],
    "uint16": [255, 256, 511, 65535],
    "uint32": [255, 65536, 16777217, 4294967295],
    "int8": [-128, -1, 12, 127],
    "int16": [-32768, -1, 255, 32767],
    "int32": [-2147483648, -16777217, 255, 2147483647],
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
    direct = read_split_times(str(movie), times)
    assert direct.dtype == expected.dtype
    np.testing.assert_array_equal(direct, expected)

    separate_times_hyperstack(str(tmp_path) + "/", movie.name)
    split = tmp_path / "movie"
    actual = read_split_times(str(split), times)
    np.testing.assert_array_equal(actual, direct)
    assert actual.dtype == direct.dtype
    for t in times:
        with tifffile.TiffFile(split / f"{t}.ome.tif") as tif:
            assert tif.series[0].kind == "ome"
            decoded = tif.asarray().reshape(shape[1:])
            assert decoded.dtype == expected.dtype
            np.testing.assert_array_equal(decoded, expected[t])

    times = [times[-1], 0, times[-1]]
    channels = list(reversed(range(shape[2])))
    if len(channels) > 1:
        channels = [channels[0], channels[-1], channels[0]]
    actual = read_split_times(str(split), times, channels=channels)
    direct = read_split_times(str(movie), times, channels=channels)
    assert actual.dtype == direct.dtype
    np.testing.assert_array_equal(actual, expected[times][:, :, channels])
    np.testing.assert_array_equal(actual, direct)


@pytest.mark.parametrize("shape", [
    (2, 2, 2, 5, 1),
    (2, 2, 2, 1, 5),
    (2, 2, 2, 1, 1),
    (2, 1, 1, 5, 4),
    (1, 1, 1, 1, 1),
])
def test_split_singleton_spatial_dimensions(tmp_path, shape):
    movie = tmp_path / "movie.tif"
    image = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    tifffile.imwrite(movie, image, photometric="minisblack", metadata={"axes": "TZCYX"})
    separate_times_hyperstack(str(tmp_path) + "/", movie.name)
    split = tmp_path / "movie"
    actual = read_split_times(str(split), range(shape[0]))
    np.testing.assert_array_equal(actual, image)
    assert actual.dtype == image.dtype
    with tifffile.TiffFile(split / "0.ome.tif") as tif:
        assert tif.series[0].kind == "ome"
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
    actual = read_split_times(str(split), [0, 1])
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

        tracker = cellSegTrack(str(source), str(results), analysis_channel=1,
                               batch_args={"batch_size": 3, "batch_overlap": 1})
        assert tracker.total_times == 4
        np.testing.assert_array_equal(tracker.hyperstack, image[:1])
        assert tracker.hyperstack.dtype == image.dtype
        save_metadata(tracker.metadata, tracker.path_to_save)
        tracker.load(restore_metadata=False)
        tracker.set_batch(batch_number=1, plotting=False)
        assert tracker.batch_times_list_global == [2, 3]
        np.testing.assert_array_equal(tracker.hyperstack, image[2:])
        assert tracker.hyperstack.dtype == image.dtype


def write_test_movie(path):
    pixels = np.arange(120, dtype=np.uint16).reshape(3, 2, 4, 5) * 257
    tifffile.imwrite(path, pixels, imagej=True, metadata={"axes": "TCYX"})
    return pixels


@pytest.mark.parametrize("filename,folder", [
    ("movie.tif", "movie"),
    ("blastocyst.control.tiff", "blastocyst.control"),
    ("blastocyst.treatment.TIFF", "blastocyst.treatment"),
    ("volume.ome.tif", "volume.ome"),
    ("volume.OME.TIFF", "volume.OME"),
])
@pytest.mark.parametrize("name_format", ["{}", "series2_t{:04d}_ch1"])
def test_split_destination_stem_and_numeric_order(tmp_path, filename, folder, name_format):
    movie = tmp_path / filename
    pixels = write_test_movie(movie)
    before = movie.read_bytes()

    separate_times_hyperstack(str(tmp_path) + "/", movie.name, name_format=name_format)

    files, indices = resolve_image_files(tmp_path / folder, name_format)
    assert indices == [0, 1, 2]
    assert set((tmp_path / folder).iterdir()) == {
        tmp_path / folder / (name_format.format(t) + ".ome.tif") for t in range(3)
    }
    split = read_split_times(str(tmp_path / folder), range(3), image_files=files)
    assert split.dtype == pixels.dtype
    np.testing.assert_array_equal(split, pixels[:, None])
    assert movie.read_bytes() == before


@pytest.mark.parametrize("name_format,opens", [
    ("fixed", 0), ("{time}", 0), ("{}_{}", 0), ("{!s}", 0),
    ("{:+03d}", 1), ("{:b}", 1), ("{:.1f}", 1),
    ("sub/{}", 1), ("prefix\0{}", 1),
])
def test_split_rejects_names_before_decoding_or_writing(tmp_path, name_format, opens):
    movie = tmp_path / "movie.tif"
    write_test_movie(movie)
    before = movie.read_bytes()
    with patch("qlivecell.celltrack.core.tools.input_tools.TiffFile", wraps=tifffile.TiffFile) as reader, \
            patch.object(tifffile.TiffFile, "asarray", side_effect=AssertionError("decoded pixels")), \
            patch.object(tifffile, "imwrite", side_effect=AssertionError("wrote output")):
        with pytest.raises(ValueError, match="name_format"):
            separate_times_hyperstack(str(tmp_path) + "/", movie.name, name_format=name_format)
    assert reader.call_count == opens
    assert list(tmp_path.iterdir()) == [movie]
    assert movie.read_bytes() == before


@pytest.mark.parametrize("existing", ["2.tif", "elsewhere.TIFF", "2.ome.tif", "elsewhere.OME.TIFF"])
def test_split_rejects_a_directory_containing_tiff_entries(tmp_path, existing):
    movie = tmp_path / "movie.tif"
    write_test_movie(movie)
    folder = tmp_path / "movie"
    folder.mkdir()
    tiff = folder / existing
    tifffile.imwrite(tiff, np.ones((4, 5), dtype=np.uint16))
    notes = folder / "notes.txt"
    notes.write_text("retain these notes")
    paths = (movie, tiff, notes)
    before = [path.read_bytes() for path in paths]
    with patch("qlivecell.celltrack.core.tools.input_tools.TiffFile", side_effect=AssertionError("opened source")), \
            patch.object(tifffile, "imwrite", side_effect=AssertionError("wrote output")):
        with pytest.raises(FileExistsError, match="already contains TIFF"):
            separate_times_hyperstack(str(tmp_path) + "/", movie.name)
    assert set(folder.iterdir()) == {tiff, notes}
    assert [path.read_bytes() for path in paths] == before


@pytest.mark.parametrize("notes_present", [False, True])
def test_split_reuses_destination_and_decodes_once(tmp_path, notes_present):
    movie = tmp_path / "movie.tif"
    pixels = write_test_movie(movie)
    before = movie.read_bytes()
    folder = tmp_path / "movie"
    folder.mkdir()
    notes = folder / "notes.txt"
    if notes_present:
        notes.write_text("retain these notes")
    original_decode = tifffile.TiffFile.asarray
    decoded = []

    def decode(tif, **kwargs):
        decoded.append(tif.filename)
        return original_decode(tif, **kwargs)

    with patch("qlivecell.celltrack.core.tools.input_tools.TiffFile", wraps=tifffile.TiffFile) as reader, \
            patch.object(tifffile.TiffFile, "asarray", decode), \
            patch.object(tifffile, "imwrite", wraps=tifffile.imwrite) as writer:
        separate_times_hyperstack(str(tmp_path) + "/", movie.name, dtype="uint8")
    assert reader.call_count == 1
    assert decoded == [movie.name]
    assert writer.call_count == len(pixels)
    assert movie.read_bytes() == before
    if notes_present:
        assert notes.read_text() == "retain these notes"
    actual = read_split_times(str(folder), range(3))
    assert actual.dtype == np.uint8
    np.testing.assert_array_equal(actual[:, 0], pixels // 257)


def test_split_exclusive_creation_protects_late_destination(tmp_path):
    movie = tmp_path / "movie.tif"
    write_test_movie(movie)
    before = movie.read_bytes()
    folder = tmp_path / "movie"
    folder.mkdir()
    output = folder / "0.ome.tif"
    original_decode = tifffile.TiffFile.asarray

    def decode(tif, **kwargs):
        tifffile.imwrite(output, np.full((4, 5), 28, dtype=np.uint16))
        return original_decode(tif, **kwargs)

    with patch.object(tifffile.TiffFile, "asarray", decode):
        with pytest.raises(FileExistsError):
            separate_times_hyperstack(str(tmp_path) + "/", movie.name)
    assert movie.read_bytes() == before
    assert set(folder.iterdir()) == {output}
    np.testing.assert_array_equal(tifffile.imread(output), np.full((4, 5), 28, dtype=np.uint16))


def test_split_rejects_a_file_in_place_of_destination_directory(tmp_path):
    movie = tmp_path / "movie.tif"
    write_test_movie(movie)
    destination = tmp_path / "movie"
    destination.write_bytes(b"existing destination")
    before = movie.read_bytes()
    with patch("qlivecell.celltrack.core.tools.input_tools.TiffFile", side_effect=AssertionError("opened source")):
        with pytest.raises(NotADirectoryError, match="movie"):
            separate_times_hyperstack(str(tmp_path) + "/", movie.name)
    assert destination.read_bytes() == b"existing destination"
    assert movie.read_bytes() == before


@pytest.mark.parametrize("dtype", ["int64", "uint64"])
def test_split_rejects_unsupported_native_dtype_before_decoding(tmp_path, dtype):
    movie = tmp_path / "movie.tif"
    image = np.array([[2**53, 2**53 + 1]], dtype=dtype)
    tifffile.imwrite(movie, image, photometric="minisblack")
    before = movie.read_bytes()

    decoded, _ = tif_reader_5D(movie)
    assert decoded.dtype == image.dtype
    np.testing.assert_array_equal(decoded[0, 0, 0], image)
    with patch("qlivecell.celltrack.core.tools.input_tools.TiffFile", wraps=tifffile.TiffFile) as reader, \
            patch.object(tifffile.TiffFile, "asarray", side_effect=AssertionError("decoded pixels")), \
            patch.object(tifffile, "imwrite", side_effect=AssertionError("wrote output")):
        with pytest.raises(ValueError, match=f"unsupported OME-TIFF output dtype {dtype}"):
            separate_times_hyperstack(str(tmp_path) + "/", movie.name)
    assert reader.call_count == 1
    assert list(tmp_path.iterdir()) == [movie]
    assert movie.read_bytes() == before


def test_split_preserves_ome_channel_names_and_order(tmp_path):
    movie = tmp_path / "movie.ome.tif"
    image = np.arange(2*2*3*4*7, dtype=np.uint16).reshape(2, 2, 3, 4, 7) + 600
    names = ["Nucleus & DNA", None, "Membrane"]
    tifffile.imwrite(movie, image.transpose(0, 2, 1, 3, 4), ome=True, photometric="minisblack",
                     metadata={"axes": "TCZYX", "Channel": [{"Name": names[0]}, {}, {"Name": names[2]}]})
    before = movie.read_bytes()
    separate_times_hyperstack(str(tmp_path) + "/", movie.name)

    folder = tmp_path / "movie.ome"
    actual = read_split_times(folder, [0, 1])
    assert actual.dtype == image.dtype
    np.testing.assert_array_equal(actual, image)
    for t in range(2):
        with tifffile.TiffFile(folder / f"{t}.ome.tif") as tif:
            channels = ElementTree.fromstring(tif.ome_metadata).findall(".//{*}Channel")
            assert [channel.get("Name") for channel in channels] == names
    assert movie.read_bytes() == before
