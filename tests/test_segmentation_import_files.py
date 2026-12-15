from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack import celltrack
from qlivecell.celltrack.core.tools.input_tools import _read_segmentation_file
from qlivecell.celltrack.core.tools.save_tools import load_metadata
from test_segmentation_import import check_reopened_masks, experiment


@pytest.mark.parametrize("suffix, axes, times, slices, explicit", [
    (".npy", "YX", 1, 1, False),
    (".NPY", "ZYX", 1, 3, True),
    (".npy", "TYX", 3, 1, False),
    (".npy", "TZYX", 3, 2, True),
    (".tif", "YX", 1, 1, True),
    (".TIFF", "ZYX", 1, 3, False),
    (".tiff", "TYX", 3, 1, True),
    (".tif", "TZYX", 3, 2, False),
])
@pytest.mark.parametrize("scope", ["plane", "stack", "track"])
def test_import_single_segmentation_file_matches_array(tmp_path, suffix, axes, times, slices, explicit, scope):
    if slices == 1:
        background, wide, dtype = -1, 300, np.int16
    else:
        background, wide, dtype = 0, 2**64 - 1, np.uint64
    native = np.full((times, slices, 6, 8), background, dtype=dtype)
    native[::2, :, 1:4, 1:5] = wide
    native[::2, :, 2, 2] = background
    native[::2, :, 1:4, 5:7] = 0 if background == -1 else 7
    labels = {"YX": native[0, 0], "ZYX": native[0], "TYX": native[:, 0], "TZYX": native}[axes]
    path = tmp_path / ("external" + suffix)
    if suffix.lower() == ".npy":
        with path.open("wb") as stream:
            np.save(stream, labels, allow_pickle=False)
    else:
        tifffile.imwrite(path, labels, photometric="minisblack", metadata={"axes": axes}, compression="deflate")
    original_labels = path.read_bytes()
    tracker, results, sources = experiment(tmp_path, native)
    original_image = sources[0].read_bytes()
    from_array = cellSegTrack(str(sources[0]), str(tmp_path / "arrays"))
    options = {"label_scope": scope, "background_label": background, "axes": axes if explicit else None}

    expected_map = from_array.import_segmentation(labels, **options)
    assert tracker.import_segmentation(str(path) if explicit else path, **options) == expected_map
    expected = [np.load(tmp_path / "arrays" / f"{t}.npy") for t in range(times)]
    np.testing.assert_array_equal([np.load(results / f"{t}.npy") for t in range(times)], expected)
    reopened = cellSegTrack(str(sources[0]), str(results))
    reopened.load()
    check_reopened_masks(reopened, np.array(expected))
    assert path.read_bytes() == original_labels
    assert sources[0].read_bytes() == original_image


def test_read_npy_labels_is_read_only_memmap(tmp_path):
    labels = np.array([[0, 2**64 - 2, 2**64 - 1]], dtype=np.uint64)
    path = tmp_path / "labels.npy"
    np.save(path, labels)
    raster, axes = _read_segmentation_file(path, "YX")
    assert isinstance(raster, np.memmap)
    assert not raster.flags.writeable
    assert raster.dtype == labels.dtype and axes == "YX"
    np.testing.assert_array_equal(raster, labels)


def test_import_ordered_segmentation_files_stream_in_source_order(tmp_path):
    source = tmp_path / "images"
    source.mkdir()
    indices = [10, 42, 100]
    sources = [source / f"frame{index:04d}.tif" for index in indices]
    native = np.zeros((3, 2, 5, 7), dtype=np.int16)
    native[0, :, 1:3, 1:3] = 8
    native[2, 0, 2:4, 2:4] = 8
    native[2, 1, 0, 0] = 3
    for path, labels in zip(sources, native):
        tifffile.imwrite(path, (labels > 0).astype(np.uint8), photometric="minisblack", metadata={"axes": "ZYX"})
    # Exercise sparse result keys by supplying the resolved association at the discovery boundary.
    associations = ([str(path) for path in sources], indices)
    original_images = [path.read_bytes() for path in sources]
    paths = [tmp_path / "z-75.tiff", tmp_path / "m-2.npy", tmp_path / "a-28.tif"]
    tifffile.imwrite(paths[0], native[0], photometric="minisblack", metadata={"axes": "ZYX"})
    np.save(paths[1], native[1])
    tifffile.imwrite(paths[2], native[2], photometric="minisblack", metadata={"axes": "ZYX"})
    original_labels = [path.read_bytes() for path in paths]
    results = tmp_path / "results"

    def observations():
        for path, index in zip(paths, indices):
            yield str(path) if index == 42 else path
            staging, = [entry for entry in results.iterdir() if entry.name != "backup"]
            assert (staging / f"{index}.npy").is_file()
            assert not (results / "metadata.json").exists()

    with patch.object(celltrack, "resolve_image_files", return_value=associations):
        tracker = cellSegTrack(str(source), str(results))
        assert tracker.import_segmentation(observations(), label_scope="track") == {8: 1, 3: 2}
        reopened = cellSegTrack(str(source), str(results))
        reopened.load()
    expected = np.where(native == 8, 1, np.where(native == 3, 2, 0)).astype(np.uint16)
    assert sorted(path.name for path in results.glob("*.npy")) == ["10.npy", "100.npy", "42.npy"]
    assert load_metadata(str(results)).source["source_indices"] == indices
    np.testing.assert_array_equal([np.load(results / f"{i}.npy") for i in indices], expected)
    check_reopened_masks(reopened, expected)
    assert [path.read_bytes() for path in paths] == original_labels
    assert [path.read_bytes() for path in sources] == original_images


@pytest.mark.parametrize("kind", ["ome", "imagej"])
def test_import_standard_tiff_uses_metadata_axes(tmp_path, kind):
    native = np.zeros((2, 3, 5, 7), dtype=np.uint16)
    native[:, 1, 1:3, 2:5] = 20
    tracker, results, _ = experiment(tmp_path, native)
    path = tmp_path / "labels.tiff"
    tifffile.imwrite(path, native, photometric="minisblack", metadata={"axes": "TZYX"},
                     ome=kind == "ome", imagej=kind == "imagej")
    assert tracker.import_segmentation(path, label_scope="track") == {20: 1}
    np.testing.assert_array_equal([np.load(results / f"{t}.npy") for t in range(2)], native == 20)


def test_import_ambiguous_tiff_uses_explicit_axes(tmp_path):
    native = np.zeros((1, 3, 5, 7), dtype=np.uint16)
    native[0, 2, 1:3, 2:5] = 20
    tracker, results, _ = experiment(tmp_path, native)
    path = tmp_path / "labels.tiff"
    tifffile.imwrite(path, native[0], photometric="minisblack", metadata=None)
    with pytest.raises(ValueError, match="ambiguous TIFF axes"):
        tracker.import_segmentation(path)
    assert tracker.import_segmentation(path, axes="ZYX") == [{20: 1}]
    np.testing.assert_array_equal(np.load(results / "0.npy"), native[0] == 20)


@pytest.mark.parametrize("kind, match", [
    ("conflict", "conflict with TIFF axes"), ("channel", "segmentation TIFF axes"),
    ("order", "segmentation TIFF axes"), ("multiple", "one TIFF image series"),
    ("pyramid", "pyramidal segmentation TIFFs"), ("sequence-time", "must have YX or ZYX axes"),
])
def test_import_rejects_unsupported_tiff_layouts(tmp_path, kind, match):
    native = np.zeros((1, 3, 5, 7), dtype=np.uint16)
    tracker, results, _ = experiment(tmp_path, native)
    path = tmp_path / "labels.tif"
    options = {}
    if kind == "multiple":
        with tifffile.TiffWriter(path) as writer:
            writer.write(native[0, 0])
            writer.write(native[0, 0, :-1])
    elif kind == "pyramid":
        with tifffile.TiffWriter(path) as writer:
            writer.write(native[0, 0], photometric="minisblack", subifds=1)
            writer.write(native[0, 0, ::2, ::2], photometric="minisblack", subfiletype=1)
    else:
        axes = {"conflict": "TYX", "channel": "CYX", "order": "ZXY", "sequence-time": "TYX"}[kind]
        tifffile.imwrite(path, native[0], photometric="minisblack", metadata={"axes": axes})
        if kind == "conflict":
            options = {"axes": "ZYX"}
    with pytest.raises(ValueError, match=match):
        tracker.import_segmentation([path] if kind == "sequence-time" else path, **options)
    assert sorted(path.name for path in results.iterdir()) == ["backup"]


def test_import_rejects_missing_ome_observation(tmp_path):
    native = np.ones((3, 1, 5, 7), dtype=np.uint16)
    tracker, results, _ = experiment(tmp_path, native)
    path = tmp_path / "incomplete.ome.tif"
    tifffile.imwrite(path, native[:, 0], ome=True, photometric="minisblack", metadata={"axes": "TYX"})
    metadata = tifffile.tiffcomment(path)
    assert 'PlaneCount="3"' in metadata
    tifffile.tiffcomment(path, metadata.replace('PlaneCount="3"', 'PlaneCount="2"'))
    with pytest.raises(ValueError, match="segmentation TIFF has missing pages"):
        tracker.import_segmentation(path)
    assert sorted(path.name for path in results.iterdir()) == ["backup"]


@pytest.mark.parametrize("failure, error, match", [
    ("missing", FileNotFoundError, "next.npy"), ("suffix", ValueError, "segmentation file"),
    ("npy-corrupt", ValueError, "could not read NPY segmentation"),
    ("tiff-corrupt", ValueError, "could not read TIFF segmentation"),
    ("npy-object", ValueError, "could not read NPY segmentation"),
    ("npy-archive", ValueError, "expected one NPY array"),
    ("npy-float", TypeError, "integer NumPy array"),
    ("tiff-float", TypeError, "integer NumPy array"),
    ("npy-shape", ValueError, "native shape"), ("tiff-shape", ValueError, "native shape"),
    ("incomplete", ValueError, "Missing segmentation for observation 1"),
    ("excessive", ValueError, "More segmentation observations"),
])
def test_import_late_file_failure_leaves_destination_empty(tmp_path, failure, error, match):
    native = np.ones((2, 1, 4, 7), dtype=np.uint16)
    tracker, results, sources = experiment(tmp_path, native)
    source_bytes = sources[0].read_bytes()
    first = tmp_path / "first.npy"
    np.save(first, native[0, 0])
    first_bytes = first.read_bytes()
    next_path = tmp_path / ("next.tiff" if failure.startswith("tiff") else "next.npy")
    if failure == "suffix":
        next_path = next_path.with_suffix(".png")
        next_path.write_bytes(b"not a supported format")
    elif failure.endswith("corrupt"):
        next_path.write_bytes(b"truncated or invalid file")
    elif failure == "npy-object":
        np.save(next_path, native[1, 0].astype(object))
    elif failure == "npy-archive":
        with next_path.open("wb") as stream:
            np.savez(stream, native[1, 0])
    elif failure not in ("missing", "incomplete", "excessive"):
        array = native[1, 0].astype(np.float32) if failure.endswith("float") else native[1, 0, :-1]
        if failure.startswith("tiff"):
            tifffile.imwrite(next_path, array, photometric="minisblack", metadata={"axes": "YX"})
        else:
            np.save(next_path, array)
    next_bytes = next_path.read_bytes() if next_path.is_file() else None
    paths = [first, next_path]
    if failure == "incomplete":
        paths = [first]
    if failure == "excessive":
        paths = [first, first, next_path]
    with pytest.raises(error, match=match):
        tracker.import_segmentation(iter(paths))
    assert sorted(path.name for path in results.iterdir()) == ["backup"]
    assert first.read_bytes() == first_bytes
    if next_bytes is not None:
        assert next_path.read_bytes() == next_bytes
    assert sources[0].read_bytes() == source_bytes
