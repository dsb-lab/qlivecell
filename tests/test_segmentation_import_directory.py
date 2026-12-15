from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack import celltrack
from qlivecell.celltrack.core.tools.input_tools import _resolve_segmentation_files
from test_segmentation_import import check_reopened_masks, experiment


@pytest.mark.parametrize("scope", ["plane", "stack", "track"])
@pytest.mark.parametrize("background", [0, -1, 255, None])
def test_import_segmentation_directory_matches_explicit_sequence(tmp_path, scope, background):
    dtype = np.int32 if background == -1 else np.uint64
    wide = 150_000 if background == -1 else 2**64 - 1
    fill = 11 if background is None else background
    native = np.full((3, 3, 6, 8), fill, dtype=dtype)
    native[::2, ::2, 1:4, 1:4] = wide
    native[::2, ::2, 2, 2] = fill
    native[::2, ::2, 4, 0] = wide
    native[::2, 1, 1:4, 4:6] = 7 if background == 0 else 0
    tracker, results, sources = experiment(tmp_path, native, directory=True)
    original_images = [path.read_bytes() for path in sources]
    directory = tmp_path / "labels"
    directory.mkdir()
    paths = [directory / name for name in ("seg0010.ome.TIF", "seg11.NPY", "seg0012.OME.tiff")]
    for path, frame in reversed(list(zip(paths, native))):
        if path.suffix.lower() == ".npy":
            with path.open("wb") as stream:
                np.save(stream, frame, allow_pickle=False)
        else:
            tifffile.imwrite(path, frame, photometric="minisblack", metadata={"axes": "ZYX"}, ome=False)
    (directory / "seg0013.npy").mkdir()
    (directory / "seg0013.png").touch()
    (directory / "seg0013_z2.tif").touch()
    original_labels = [path.read_bytes() for path in paths]
    batch_args = {"name_format": "frame{:04d}"}
    explicit = cellSegTrack(str(sources[0].parent), str(tmp_path / "explicit"), batch_args=batch_args)
    options = {"label_scope": scope, "background_label": background}

    expected_map = explicit.import_segmentation(paths, **options)
    assert tracker.import_segmentation(directory, name_format="seg{:04d}", **options) == expected_map
    expected = [np.load(tmp_path / "explicit" / f"{i}.npy") for i in range(10, 13)]
    np.testing.assert_array_equal([np.load(results / f"{i}.npy") for i in range(10, 13)], expected)
    reopened = cellSegTrack(str(sources[0].parent), str(results), batch_args=batch_args)
    reopened.load()
    check_reopened_masks(reopened, np.array(expected))
    assert [path.read_bytes() for path in paths] == original_labels
    assert [path.read_bytes() for path in sources] == original_images


def test_import_segmentation_directory_uses_numeric_indices_and_ignores_width(tmp_path):
    native = np.zeros((11, 1, 5, 6), dtype=np.uint16)
    tracker, results, _ = experiment(tmp_path, native)
    directory = tmp_path / "labels"
    directory.mkdir()
    for t in reversed(range(11)):
        frame = native[t, 0].copy()
        frame[1:3, 2:4] = 100 + t
        path = directory / f"well7_t{t}_ch2.NPY"
        with path.open("wb") as stream:
            np.save(stream, frame)
    (directory / "well7_t0000_ch2.TIFF").touch()
    (directory / "well7_t11_ch2.npy.old").touch()

    result = tracker.import_segmentation(str(directory), name_format="well7_t{:04d}_ch2.npy", axes="YX")
    assert result == [{100 + t: t + 1} for t in range(11)]
    assert np.load(results / "2.npy")[0, 1, 2] == 3
    assert np.load(results / "10.npy")[0, 1, 2] == 11
    assert _resolve_segmentation_files(directory, "well7_t{:04}_ch2.npy", range(11)) == [
        str(directory / f"well7_t{t}_ch2.NPY") for t in range(11)
    ]


def test_resolve_segmentation_files_preserves_sparse_source_order(tmp_path):
    paths = [tmp_path / name for name in ("t10.ome.tif", "t2.OME.TIFF", "t0400.npy")]
    for path in paths:
        path.touch()
    assert _resolve_segmentation_files(tmp_path, "t{:04d}", [10, 2, 400]) == [str(path) for path in paths]


def test_import_segmentation_directory_single_stack(tmp_path):
    native = np.zeros((1, 3, 5, 7), dtype=np.uint16)
    native[0, ::2, 1:4, 2:5] = 7
    tracker, results, _ = experiment(tmp_path, native)
    directory = tmp_path / "labels"
    directory.mkdir()
    tifffile.imwrite(directory / "t000.ome.tiff", native[0], ome=True,
                     photometric="minisblack", metadata={"axes": "ZYX"})
    assert tracker.import_segmentation(directory, name_format="t{:04d}") == [{7: 1}]
    np.testing.assert_array_equal(np.load(results / "0.npy"), native[0] == 7)


@pytest.mark.parametrize("names, match", [
    ([], r"no segmentation files match name_format 't\{\}'"),
    (["notes.txt", "other.tiff", "t0.npz"], "no segmentation files match"),
    (["t0.npy", "t2.npy"], r"Missing indices: \[1\]"),
    (["t0.npy", "t1.npy", "t2.npy", "t9.npy"], r"Unexpected indices: \[9\]"),
    (["t1.npy", "t2.npy", "t3.npy"], r"Missing indices: \[0\]. Unexpected indices: \[3\]"),
    (["t0.npy", "t00.npy", "t1.npy", "t2.npy"], "duplicate segmentation index 0"),
    (["t0.npy", "t00.ome.tif", "t1.npy", "t2.npy"], "duplicate segmentation index 0"),
])
def test_import_segmentation_directory_validates_before_decoding(tmp_path, names, match):
    native = np.zeros((3, 1, 5, 7), dtype=np.uint16)
    tracker, results, _ = experiment(tmp_path, native)
    directory = tmp_path / "labels"
    directory.mkdir()
    for name in names:
        (directory / name).touch()
    with patch.object(celltrack, "_read_segmentation_file", side_effect=AssertionError("decoded a label file")):
        with pytest.raises(ValueError, match=match):
            tracker.import_segmentation(directory, name_format="t{}")
    assert sorted(path.name for path in results.iterdir()) == ["backup"]


@pytest.mark.parametrize("name_format, error, match", [
    (None, ValueError, "supply name_format"),
    (12, TypeError, "must be a string"),
    ("z{}_t{}.npy", ValueError, "one positional time-point field"),
    ("t{time}.tiff", ValueError, "one positional time-point field"),
    ("t{!r}.npy", ValueError, "one positional time-point field"),
    ("t{:x}.npy", ValueError, "decimal time-point field"),
    ("t{:02f}.npy", ValueError, "decimal time-point field"),
    ("nested/t{}.npy", ValueError, "must describe a filename"),
])
def test_import_segmentation_directory_rejects_bad_format(tmp_path, name_format, error, match):
    native = np.zeros((1, 1, 5, 7), dtype=np.uint16)
    tracker, _, _ = experiment(tmp_path, native)
    directory = tmp_path / "labels"
    directory.mkdir()
    with patch.object(celltrack, "_read_segmentation_file", side_effect=AssertionError("decoded a label file")):
        with pytest.raises(error, match=match):
            tracker.import_segmentation(directory, name_format=name_format)


@pytest.mark.parametrize("kind", ["array", "file", "iterable"])
def test_import_segmentation_name_format_rejects_non_directory_inputs(tmp_path, kind):
    native = np.zeros((1, 1, 5, 7), dtype=np.uint16)
    tracker, _, _ = experiment(tmp_path, native)
    path = tmp_path / "labels.npy"
    np.save(path, native)
    segmentations = {"array": native, "file": path, "iterable": [path]}[kind]
    with patch.object(celltrack, "_read_segmentation_file", side_effect=AssertionError("decoded a label file")):
        with pytest.raises(ValueError, match="name_format is only supported for segmentation directories"):
            tracker.import_segmentation(segmentations, name_format="t{}.npy")


@pytest.mark.parametrize("kind, match", [
    ("tiff-movie", "must have YX or ZYX axes"), ("npy-movie", "does not match native shape"),
    ("z-planes", "does not match native shape"),
])
def test_import_segmentation_directory_requires_complete_observations(tmp_path, kind, match):
    native = np.zeros((2, 2, 5, 7), dtype=np.uint16)
    tracker, results, _ = experiment(tmp_path, native)
    directory = tmp_path / "labels"
    directory.mkdir()
    if kind == "tiff-movie":
        tifffile.imwrite(directory / "t0.tiff", native[:, 0], photometric="minisblack", metadata={"axes": "TYX"})
    else:
        np.save(directory / "t0.npy", native if kind == "npy-movie" else native[0, 0])
    np.save(directory / "t1.npy", native[1])
    with pytest.raises(ValueError, match=match):
        tracker.import_segmentation(directory, name_format="t{}")
    assert sorted(path.name for path in results.iterdir()) == ["backup"]


def test_import_segmentation_directory_rolls_back_after_corrupt_later_file(tmp_path):
    native = np.ones((2, 1, 5, 7), dtype=np.uint16)
    tracker, results, sources = experiment(tmp_path, native)
    directory = tmp_path / "labels"
    directory.mkdir()
    first = directory / "t0000.npy"
    bad = directory / "t1.tiff"
    np.save(first, native[0, 0])
    bad.write_bytes(b"corrupt TIFF")
    source_bytes = sources[0].read_bytes()
    original = [path.read_bytes() for path in (first, bad)]
    decode = celltrack._read_segmentation_file
    opened = []

    def read_label(path, axes):
        opened.append(path)
        if path == str(bad):
            staging, = [entry for entry in results.iterdir() if entry.name != "backup"]
            assert (staging / "0.npy").is_file()
            assert not (results / "metadata.json").exists()
        return decode(path, axes)

    with patch.object(celltrack, "_read_segmentation_file", side_effect=read_label):
        with pytest.raises(ValueError, match="could not read TIFF segmentation"):
            tracker.import_segmentation(directory, name_format="t{:04d}")
    assert opened == [str(first), str(bad)]
    assert sorted(path.name for path in results.iterdir()) == ["backup"]
    assert [path.read_bytes() for path in (first, bad)] == original
    assert sources[0].read_bytes() == source_bytes
