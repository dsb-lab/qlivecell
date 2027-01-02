from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack import celltrack
from qlivecell.celltrack.core.dataclasses import MAX_CELL_LABEL
from qlivecell.celltrack.core.tools.save_tools import load_metadata


def experiment(tmp_path, native, *, directory=False, method="greedy"):
    images = np.where(native > 0, 100, 5).astype(np.uint8)
    if directory:
        source = tmp_path / "images"
        source.mkdir()
        sources = [source / f"frame{i:04d}.tif" for i in range(10, 10 + len(images))]
        for path, frame in reversed(list(zip(sources, images))):
            tifffile.imwrite(path, frame, photometric="minisblack", metadata={"axes": "ZYX"})
    else:
        source = tmp_path / "movie.tif"
        sources = [source]
        tifffile.imwrite(source, images, photometric="minisblack", metadata={"axes": "TZYX"})
    args = {"method": method, "z_th_units": "planes", "z_th": 2}
    if method == "greedy":
        args.update(distance_th_units="px", distance_th=4)
    else:
        args["distance_units"] = "px"
    results = tmp_path / "results"
    tracker = cellSegTrack(str(source), str(results), tracking_args=args,
                           batch_args={"name_format": "frame{:04d}"})
    return tracker, results, sources


def check_reopened_masks(reopened, expected):
    assert reopened._seg_args["model"] is None
    rebuilt = np.zeros_like(expected)
    for cell in reopened.jitcells:
        for i, t in enumerate(cell.times):
            for j, z in enumerate(cell.zs[i]):
                x, y = cell.masks[i][j].T
                assert not rebuilt[t, z, y, x].any()
                rebuilt[t, z, y, x] = cell.label + 1
    np.testing.assert_array_equal(rebuilt, expected)


@pytest.mark.parametrize("axes, times, slices", [
    ("YX", 1, 1), ("ZYX", 1, 3), ("TYX", 2, 1), ("TZYX", 3, 2),
])
@pytest.mark.parametrize("explicit", [False, True])
def test_import_native_array_layout(tmp_path, axes, times, slices, explicit):
    native = np.zeros((times, slices, 6, 10), dtype=np.int64)
    native[..., 2:5, 3:6] = 9_000_000
    tracker, results, _ = experiment(tmp_path, native)
    labels = {"YX": native[0, 0], "ZYX": native[0],
              "TYX": native[:, 0], "TZYX": native}[axes]
    labels.flags.writeable = False
    mapping = tracker.import_segmentation(labels, axes=axes if explicit else None)

    assert mapping == [{9_000_000: t + 1} for t in range(times)]
    for t, frame in enumerate(native):
        saved = np.load(results / f"{t}.npy")
        assert saved.dtype == np.uint16
        np.testing.assert_array_equal(saved, np.where(frame, t + 1, 0))


@pytest.mark.parametrize("axes", [None, "TYX", "ZYX"])
def test_import_ambiguous_singleton_layout(tmp_path, axes):
    native = np.ones((1, 1, 6, 10), dtype=np.uint16)
    tracker, results, _ = experiment(tmp_path, native)
    if axes is None:
        with pytest.raises(ValueError, match="Ambiguous segmentation shape"):
            tracker.import_segmentation(native[0])
        assert sorted(path.name for path in results.iterdir()) == ["backup"]
    else:
        assert tracker.import_segmentation(native[0], axes=axes) == [{1: 1}]
        np.testing.assert_array_equal(np.load(results / "0.npy"), native[0])


@pytest.mark.parametrize("as_generator", [False, True], ids=["list", "generator"])
def test_import_exact_masks_and_independent_stack_labels(tmp_path, as_generator):
    native = np.zeros((3, 3, 8, 12), dtype=np.uint64)
    wide = 2**64 - 1
    native[:, 0, 1:6, 1:6] = wide
    native[:, 0, 3, 3] = 0
    native[:, 0, 1:3, 4:6] = 0
    native[:, 0, 5, 6:8] = wide
    native[:, 0, 0, 0] = wide
    native[:, 2, 3, 3] = wide
    native[:, 0, 4:6, 8:10] = 150_000
    native[:, 1, 7, 11] = 7
    before = native.copy()
    expected = np.zeros_like(native, dtype=np.uint16)
    mapping = []
    for t, frame in enumerate(native):
        labels = {7: 3*t + 1, 150_000: 3*t + 2, wide: 3*t + 3}
        for source, stored in labels.items():
            expected[t][frame == source] = stored
        mapping.append(labels)

    tracker, results, sources = experiment(tmp_path, native, directory=True)
    source_bytes = [path.read_bytes() for path in sources]
    supplied = []
    axes = "ZYX" if as_generator else None
    if as_generator:
        def frames():
            # Reuse the same input buffer as a streaming reader could do.
            frame = np.empty_like(native[0])
            for t, source in enumerate(native):
                frame[:] = source
                supplied.append(t)
                yield frame
                np.testing.assert_array_equal(frame, source)
                assert not (results / "metadata.json").exists()
        observations = frames()
    else:
        observations = list(native)

    with (patch.object(tracker, "segment", side_effect=AssertionError("inference")),
          patch.object(tracker, "track", side_effect=AssertionError("tracking")),
          patch.object(tracker, "load", side_effect=AssertionError("reopening")),
          patch.object(celltrack, "save_cells_to_labels_stack", side_effect=AssertionError("rasterization"))):
        assert tracker.import_segmentation(observations, axes=axes) == mapping

    if as_generator:
        assert supplied == [0, 1, 2]
    assert sorted(path.name for path in results.iterdir()) == ["10.npy", "11.npy", "12.npy", "backup", "metadata.json"]
    np.testing.assert_array_equal([np.load(results / f"{i}.npy") for i in (10, 11, 12)], expected)
    metadata = load_metadata(str(results))
    assert metadata.source["source_indices"] == [10, 11, 12]
    assert metadata.args["seg_args"]["method"] is None and metadata.args["seg_args"]["model"] is None
    reopened = cellSegTrack(str(sources[0].parent), str(results), batch_args={"name_format": "frame{:04d}"})
    reopened.load()
    check_reopened_masks(reopened, expected)
    assert sorted(list(cell.times) for cell in reopened.jitcells) == [[0]]*3 + [[1]]*3 + [[2]]*3
    np.testing.assert_array_equal(native, before)
    assert [path.read_bytes() for path in sources] == source_bytes


@pytest.mark.parametrize("method", ["greedy", "hungarian"])
@pytest.mark.parametrize("all_empty", [False, True])
def test_track_imported_results_with_empty_observations(tmp_path, method, all_empty):
    native = np.zeros((6, 1, 8, 13), dtype=np.uint32)
    if not all_empty:
        native[1, 0, 2:5, 2:5] = 70_000
        native[2, 0, 2:5, 3:6] = 80_000
        native[4, 0, 2:5, 2:5] = 70_000

    tracker, results, sources = experiment(tmp_path, native, method=method)
    original = sources[0].read_bytes()
    before = native.copy()
    observations = (frame[0] for frame in native)
    mapping = tracker.import_segmentation(observations, axes="YX")
    assert mapping == ([{}, {70_000: 1}, {80_000: 2}, {}, {70_000: 3}, {}] if not all_empty else [{}]*6)
    tracker.track()
    results = Path(tracker.path_to_save)
    rasters = [np.load(results / f"{t}.npy") for t in range(6)]
    np.testing.assert_array_equal(np.array(rasters) > 0, native > 0)
    if not all_empty:
        # The existing allocator begins with logical label 1 after an empty first frame.
        for t, label in ((1, 2), (2, 2), (4, 3)):
            np.testing.assert_array_equal(rasters[t], np.where(native[t], label, 0))

    reopened = cellSegTrack(str(sources[0]), str(results))
    reopened.load()
    expected = np.zeros_like(native, dtype=np.uint16)
    expected[1:3] = native[1:3] > 0
    expected[4] = np.where(native[4], 2, 0)
    check_reopened_masks(reopened, expected)
    np.testing.assert_array_equal(native, before)
    assert sources[0].read_bytes() == original


@pytest.mark.parametrize("kind, error, message", [
    ("negative", ValueError, "negative labels"),
    ("float", TypeError, "integer NumPy array"),
    ("bool", TypeError, "integer NumPy array"),
    ("object", TypeError, "integer NumPy array"),
    ("masked", TypeError, "integer NumPy array"),
    ("missing", ValueError, "Missing segmentation"),
    ("none", TypeError, "integer NumPy array"),
    ("excess", ValueError, "More segmentation observations"),
    ("shape", ValueError, "native shape"),
    ("z", ValueError, "native shape"),
    ("axes", ValueError, "Axes for an iterable"),
    ("channel", ValueError, "Segmentation axes"),
    ("array-shape", ValueError, "native experiment"),
    ("directory", ValueError, "supply name_format for a segmentation directory"),
    ("unknown", ValueError, "only supports"),
    ("volume", ValueError, "only supports"),
])
def test_invalid_import_leaves_destination_empty(tmp_path, kind, error, message):
    native = np.ones((2, 1, 5, 8), dtype=np.uint16)
    tracker, results, _ = experiment(tmp_path, native)
    options = {}
    last = native[1]
    frames = [native[0], last]
    if kind == "negative":
        frames[-1] = -last.astype(np.int16)
    elif kind in ("float", "bool", "object"):
        frames[-1] = last.astype(kind)
    elif kind == "masked":
        frames[-1] = np.ma.masked_array(last, mask=True)
    elif kind == "missing":
        frames.pop()
    elif kind == "none":
        frames[-1] = None
    elif kind == "excess":
        frames.append(last)
    elif kind == "shape":
        frames[-1] = last[:, :, :-1]
    elif kind == "z":
        frames[-1] = np.repeat(last, 2, axis=0)
    elif kind == "axes":
        options["axes"] = "TZYX"
    elif kind == "channel":
        options["axes"] = "TZCYX"
    elif kind == "array-shape":
        frames = native[:1]
    elif kind == "directory":
        frames = tmp_path
    else:
        options["label_scope"] = kind
    with pytest.raises(error, match=message):
        tracker.import_segmentation(frames, **options)
    assert sorted(path.name for path in results.iterdir()) == ["backup"]
    # A corrected retry uses the same experiment and destination.
    assert tracker.import_segmentation(native) == [{1: 1}, {1: 2}]


@pytest.mark.parametrize("overflow", [False, True])
def test_import_total_label_capacity(tmp_path, overflow):
    native = np.zeros((3, 1, 257, 255), dtype=np.uint64)
    native[0].flat[:MAX_CELL_LABEL] = np.arange(1, MAX_CELL_LABEL + 1, dtype=np.uint64) * 100_000
    native[1, 0, 0, 0] = 2**64 - 1
    if overflow:
        native[2, 0, 0, 0] = 1
    tracker, results, _ = experiment(tmp_path, native)
    if overflow:
        with pytest.raises(OverflowError, match="Maximum cell label capacity"):
            tracker.import_segmentation(native)
        assert sorted(path.name for path in results.iterdir()) == ["backup"]
    else:
        mapping = tracker.import_segmentation(native)
        assert len(mapping[0]) == MAX_CELL_LABEL
        assert mapping[0][MAX_CELL_LABEL * 100_000] == MAX_CELL_LABEL
        assert mapping[1:] == [{2**64 - 1: MAX_CELL_LABEL + 1}, {}]
        expected = np.zeros_like(native[0], dtype=np.uint16)
        expected.flat[:MAX_CELL_LABEL] = np.arange(1, MAX_CELL_LABEL + 1, dtype=np.uint16)
        np.testing.assert_array_equal(np.load(results / "0.npy"), expected)
        np.testing.assert_array_equal(np.load(results / "1.npy"), np.where(native[1], MAX_CELL_LABEL + 1, 0))
        assert not np.load(results / "2.npy").any()


def test_import_rejects_oversized_native_coordinates(tmp_path):
    native = np.ones((1, 1, 2, 65537), dtype=np.uint8)
    tracker, results, _ = experiment(tmp_path, native)
    with pytest.raises(ValueError, match="coordinate capacity"):
        tracker.import_segmentation(native)
    assert sorted(path.name for path in results.iterdir()) == ["backup"]


@pytest.mark.parametrize("existing", ["experiment", "unrelated", "backup"])
def test_import_preserves_existing_destination(tmp_path, existing):
    native = np.ones((2, 1, 5, 8), dtype=np.uint16)
    tracker, results, _ = experiment(tmp_path, native)
    if existing == "experiment":
        tracker.import_segmentation(native)
    elif existing == "unrelated":
        (results / "other.txt").write_text("leave intact")
    else:
        (results / "backup" / "old.npy").write_bytes(b"leave intact")
    before = {path: path.read_bytes() for path in results.rglob("*") if path.is_file()}
    with pytest.raises(FileExistsError, match="fresh results directory"):
        tracker.import_segmentation(native)
    assert {path: path.read_bytes() for path in results.rglob("*") if path.is_file()} == before


def test_import_cleans_up_if_publication_fails(tmp_path):
    native = np.ones((2, 1, 5, 8), dtype=np.uint16)
    tracker, results, _ = experiment(tmp_path, native)
    replace = celltrack.os.replace

    def fail_metadata(source, destination):
        if destination == str(results / "metadata.json"):
            raise OSError("failed to publish metadata")
        replace(source, destination)

    with patch.object(celltrack.os, "replace", side_effect=fail_metadata):
        with pytest.raises(OSError, match="failed to publish metadata"):
            tracker.import_segmentation(native)
    assert sorted(path.name for path in results.iterdir()) == ["backup"]


def test_import_never_overwrites_a_late_destination_file(tmp_path):
    native = np.ones((2, 1, 5, 8), dtype=np.uint16)
    tracker, results, _ = experiment(tmp_path, native)

    def frames():
        yield native[0]
        yield native[1]
        (results / "1.npy").write_bytes(b"other writer")

    with pytest.raises(FileExistsError):
        tracker.import_segmentation(frames())
    assert sorted(path.name for path in results.iterdir()) == ["1.npy", "backup"]
    assert (results / "1.npy").read_bytes() == b"other writer"


@pytest.mark.parametrize("values, dtype, background, stored, mapping", [
    ([0, 7, 0, 48], np.uint8, 0, [0, 1, 0, 2], {7: 1, 48: 2}),
    ([0, 7, 0, 48], np.uint8, None, [1, 2, 1, 3], {0: 1, 7: 2, 48: 3}),
    ([-1, 0, -1, 7], np.int16, -1, [0, 1, 0, 2], {0: 1, 7: 2}),
    ([0, 7, 255, 150_000], np.uint32, 255, [1, 2, 0, 3], {0: 1, 7: 2, 150_000: 3}),
    ([0, 7, 48, 255], np.uint8, 255, [1, 2, 3, 0], {0: 1, 7: 2, 48: 3}),
    ([0, 7, 0, 48], np.uint8, 255, [1, 2, 1, 3], {0: 1, 7: 2, 48: 3}),
    ([0, 7, 255, 48], np.uint8, -1, [1, 2, 4, 3], {0: 1, 7: 2, 48: 3, 255: 4}),
    ([0, 7, 0, 48], np.uint8, 256, [1, 2, 1, 3], {0: 1, 7: 2, 48: 3}),
    ([0, 7, 255, 255], np.uint8, 255, [1, 2, 0, 0], {0: 1, 7: 2}),
    ([0, 2**64 - 2, 2**64 - 1, 7], np.uint64, np.uint64(2**64 - 2),
     [1, 0, 3, 2], {0: 1, 7: 2, 2**64 - 1: 3}),
    ([0, 2**64 - 2, 2**64 - 1, 7], np.uint64, 2**64,
     [1, 3, 4, 2], {0: 1, 7: 2, 2**64 - 2: 3, 2**64 - 1: 4}),
])
def test_import_background_label(tmp_path, values, dtype, background, stored, mapping):
    native = np.array(values, dtype=dtype).reshape(1, 1, 2, 2)
    tracker, results, _ = experiment(tmp_path, native)
    assert tracker.import_segmentation(native, background_label=background) == [mapping]
    np.testing.assert_array_equal(np.load(results / "0.npy"), np.reshape(stored, (1, 2, 2)))
    np.testing.assert_array_equal(native.ravel(), np.array(values, dtype=dtype))


@pytest.mark.parametrize("background", [np.int16(-1), np.int16(255)])
def test_import_reopens_zero_objects_and_background_frames(tmp_path, background):
    native = np.full((3, 3, 6, 8), background, dtype=np.int16)
    native[::2, 0, 1:4, 1:4] = 0
    native[::2, 0, 2, 2] = background
    native[::2, 2, 4, 5] = 0
    native[::2, 0, 1:4, 4] = 7
    tracker, results, sources = experiment(tmp_path, native)
    original = sources[0].read_bytes()

    assert tracker.import_segmentation(native, background_label=background) == [{0: 1, 7: 2}, {}, {0: 3, 7: 4}]
    expected = np.zeros_like(native, dtype=np.uint16)
    expected[0][native[0] == 0] = 1
    expected[0][native[0] == 7] = 2
    expected[2][native[2] == 0] = 3
    expected[2][native[2] == 7] = 4
    np.testing.assert_array_equal([np.load(results / f"{t}.npy") for t in range(3)], expected)
    reopened = cellSegTrack(str(sources[0]), str(results))
    reopened.load()
    check_reopened_masks(reopened, expected)
    assert sources[0].read_bytes() == original


@pytest.mark.parametrize("background", [True, np.bool_(False), 0.0, np.float64(1.5), "255", np.array(0)])
def test_import_rejects_noninteger_background(tmp_path, background):
    native = np.ones((1, 1, 4, 5), dtype=np.uint8)
    tracker, results, _ = experiment(tmp_path, native)
    with pytest.raises(TypeError, match="background_label must be an integer or None"):
        tracker.import_segmentation(native, background_label=background)
    assert sorted(path.name for path in results.iterdir()) == ["backup"]


@pytest.mark.parametrize("background", [-1, None])
def test_import_rejects_negative_objects(tmp_path, background):
    native = np.zeros((2, 1, 4, 5), dtype=np.int16)
    native[1, 0, 1, 1:3] = [-1, -2]
    tracker, results, _ = experiment(tmp_path, native)
    with pytest.raises(ValueError, match="observation 1 contains negative labels"):
        tracker.import_segmentation(native, background_label=background)
    assert sorted(path.name for path in results.iterdir()) == ["backup"]


@pytest.mark.parametrize("background, repeat_last, overflow", [
    (None, False, True), (None, True, False), (32_500, False, False), (65_535, False, False),
])
def test_import_capacity_with_other_backgrounds(tmp_path, background, repeat_last, overflow):
    native = np.arange(65_536, dtype=np.uint32).reshape(1, 1, 256, 256)
    if repeat_last:
        native.flat[-1] = native.flat[-2]
    tracker, results, _ = experiment(tmp_path, native)
    if overflow:
        with pytest.raises(OverflowError, match="Maximum cell label capacity"):
            tracker.import_segmentation(native, background_label=background)
        assert sorted(path.name for path in results.iterdir()) == ["backup"]
    else:
        mapping, = tracker.import_segmentation(native, background_label=background)
        assert len(mapping) == MAX_CELL_LABEL + 1
        assert background not in mapping
        assert mapping[0] == 1
        expected = np.arange(1, 65_537, dtype=np.uint32)
        if repeat_last:
            expected[-1] = expected[-2]
        else:
            expected[background] = 0
            expected[background + 1:] -= 1
        np.testing.assert_array_equal(np.load(results / "0.npy").ravel(), expected)


def test_import_plane_scope_single_yx_image(tmp_path):
    image = np.array([[0, 7, 7], [20, 0, 7]], dtype=np.uint16)
    tracker, results, _ = experiment(tmp_path, image[None, None])
    assert tracker.import_segmentation(image, label_scope="plane") == [[{7: 1, 20: 2}]]
    np.testing.assert_array_equal(np.load(results / "0.npy"), [[[0, 1, 1], [2, 0, 1]]])


@pytest.mark.parametrize("label_scope", ["stack", "plane"])
@pytest.mark.parametrize("stream", [False, True])
def test_import_plane_scope_geometry_and_reopening(tmp_path, label_scope, stream):
    wide = 2**64 - 1
    native = np.zeros((3, 3, 8, 12), dtype=np.uint64)
    native[::2, ::2, 1:6, 1:6] = wide
    native[::2, ::2, 3, 3] = 0
    native[::2, ::2, 1:3, 4:6] = 0
    native[::2, ::2, 5, 6:8] = wide
    native[::2, ::2, 0, 0] = wide
    native[::2, ::2, 3:5, 6:9] = 7
    before = native.copy()
    if label_scope == "plane":
        expected_maps = [[{7: 1, wide: 2}, {}, {7: 3, wide: 4}], [{}, {}, {}],
                         [{7: 5, wide: 6}, {}, {7: 7, wide: 8}]]
        planes = expected_maps
    else:
        expected_maps = [{7: 1, wide: 2}, {}, {7: 3, wide: 4}]
        planes = [[expected_maps[0], {}, expected_maps[0]], [{}, {}, {}],
                  [expected_maps[2], {}, expected_maps[2]]]
    expected = np.zeros(native.shape, dtype=np.uint16)
    for t, frame in enumerate(planes):
        for z, mapping in enumerate(frame):
            for external, stored in mapping.items():
                expected[t, z][native[t, z] == external] = stored

    tracker, results, sources = experiment(tmp_path, native, directory=True)
    source_bytes = [path.read_bytes() for path in sources]
    if stream:
        def frames():
            frame = np.empty_like(native[0])
            for t, source in enumerate(native):
                frame[:] = source
                yield frame
                np.testing.assert_array_equal(frame, source)
                assert not (results / f"{t + 10}.npy").exists()
                assert not (results / "metadata.json").exists()
        observations = frames()
        axes = "ZYX"
    else:
        observations = native
        axes = "TZYX"

    with (patch.object(tracker, "segment", side_effect=AssertionError("inference")),
          patch.object(tracker, "track", side_effect=AssertionError("tracking")),
          patch.object(tracker, "load", side_effect=AssertionError("reopening"))):
        assert tracker.import_segmentation(observations, label_scope=label_scope, axes=axes) == expected_maps

    assert sorted(path.name for path in results.iterdir()) == ["10.npy", "11.npy", "12.npy", "backup", "metadata.json"]
    saved = [np.load(results / f"{i}.npy") for i in (10, 11, 12)]
    assert all(raster.dtype == np.uint16 for raster in saved)
    np.testing.assert_array_equal(saved, expected)
    reopened = cellSegTrack(str(sources[0].parent), str(results), batch_args={"name_format": "frame{:04d}"})
    reopened.load()
    check_reopened_masks(reopened, expected)
    times_and_planes = sorted((list(cell.times), list(cell.zs[0])) for cell in reopened.jitcells)
    if label_scope == "plane":
        assert times_and_planes == [([t], [z]) for t in (0, 2) for z in (0, 2) for _ in range(2)]
    else:
        assert times_and_planes == [([t], [0, 2]) for t in (0, 0, 2, 2)]
    np.testing.assert_array_equal(native, before)
    assert [path.read_bytes() for path in sources] == source_bytes


@pytest.mark.parametrize("dtype, pixels, background, first, second, mapped", [
    (np.uint8, [0, 7, 0, 7], 0, {7: 1}, {7: 2}, [[0, 1, 0, 1], [0, 2, 0, 2]]),
    (np.uint8, [0, 7, 0, 7], None, {0: 1, 7: 2}, {0: 3, 7: 4}, [[1, 2, 1, 2], [3, 4, 3, 4]]),
    (np.uint8, [0, 255, 7, 255], 255, {0: 1, 7: 2}, {0: 3, 7: 4}, [[1, 0, 2, 0], [3, 0, 4, 0]]),
    (np.int16, [0, -1, 7, -1], -1, {0: 1, 7: 2}, {0: 3, 7: 4}, [[1, 0, 2, 0], [3, 0, 4, 0]]),
    (np.uint8, [0, 7, 0, 7], 255, {0: 1, 7: 2}, {0: 3, 7: 4}, [[1, 2, 1, 2], [3, 4, 3, 4]]),
    (np.uint8, [0, 255, 0, 255], -1, {0: 1, 255: 2}, {0: 3, 255: 4}, [[1, 2, 1, 2], [3, 4, 3, 4]]),
    (np.uint64, [0, 2**64 - 2, 2**64 - 1, 0], np.uint64(2**64 - 2),
     {0: 1, 2**64 - 1: 2}, {0: 3, 2**64 - 1: 4}, [[1, 0, 2, 1], [3, 0, 4, 3]]),
])
def test_import_plane_scope_background(tmp_path, dtype, pixels, background, first, second, mapped):
    native = np.array([pixels, pixels], dtype=dtype).reshape(1, 2, 2, 2)
    tracker, results, _ = experiment(tmp_path, native)
    mapping = tracker.import_segmentation(native[0], label_scope="plane", background_label=background)
    assert mapping == [[first, second]]
    np.testing.assert_array_equal(np.load(results / "0.npy"), np.reshape(mapped, (2, 2, 2)))


@pytest.mark.parametrize("overflow", [False, True])
def test_import_plane_scope_capacity(tmp_path, overflow):
    ids = np.arange(1, 32_769, dtype=np.uint64).reshape(256, 128)
    native = np.zeros((2, 2, *ids.shape), dtype=np.uint64)
    native[0, 0] = ids
    native[1, 0] = ids
    native[1, 0, -1, -1] = 0
    if overflow:
        native[1, 1, 0, 0] = 1
    tracker, results, _ = experiment(tmp_path, native)

    if overflow:
        with pytest.raises(OverflowError, match="Maximum cell label capacity"):
            tracker.import_segmentation(native, label_scope="plane")
        assert sorted(path.name for path in results.iterdir()) == ["backup"]
    else:
        mapping = tracker.import_segmentation(native, label_scope="plane")
        assert mapping == [[{i: i for i in range(1, 32_769)}, {}],
                           [{i: i + 32_768 for i in range(1, 32_768)}, {}]]
        expected = np.zeros(native.shape, dtype=np.uint16)
        expected[0, 0] = ids
        expected[1, 0] = np.where(native[1, 0] == 0, 0, ids + 32_768)
        np.testing.assert_array_equal([np.load(results / f"{t}.npy") for t in range(2)], expected)


@pytest.mark.parametrize("failure", ["missing", "negative", "existing"])
def test_import_plane_scope_leaves_destination_intact(tmp_path, failure):
    native = np.zeros((2, 2, 4, 5), dtype=np.int16)
    tracker, results, _ = experiment(tmp_path, native)
    if failure == "missing":
        with pytest.raises(ValueError, match="Missing segmentation for observation 1"):
            tracker.import_segmentation([native[0]], label_scope="plane", background_label=-1)
    elif failure == "negative":
        native[1, 1, 0, 0] = -2
        with pytest.raises(ValueError, match="observation 1 contains negative labels"):
            tracker.import_segmentation(native, label_scope="plane", background_label=-1)
    else:
        path = results / "0.npy"
        path.write_bytes(b"previous result")
        with pytest.raises(FileExistsError, match="fresh results directory"):
            tracker.import_segmentation(native, label_scope="plane")
        assert path.read_bytes() == b"previous result"
        assert sorted(path.name for path in results.iterdir()) == ["0.npy", "backup"]
        return
    assert sorted(path.name for path in results.iterdir()) == ["backup"]


def test_import_track_scope_single_yx_image(tmp_path):
    image = np.array([[0, 7, 7], [20, 0, 7]], dtype=np.uint16)
    tracker, results, _ = experiment(tmp_path, image[None, None])
    assert tracker.import_segmentation(image, label_scope="track") == {7: 1, 20: 2}
    np.testing.assert_array_equal(np.load(results / "0.npy"), [[[0, 1, 1], [2, 0, 1]]])


@pytest.mark.parametrize("stream", [False, True])
def test_import_track_scope_reopens_global_identities(tmp_path, stream):
    wide = 2**64 - 1
    native = np.zeros((7, 3, 8, 12), dtype=np.uint64)
    native[[0, 4], 0, 1:5, 1:5] = 7
    native[[0, 4], 0, 2, 2] = 0
    native[[0, 4], 0, 0, 0] = 7
    native[[0, 4], 2, 5, 1] = 7
    native[:2, 1, 2:4, 6:9] = wide
    native[[1, 4, 6], 2, 1:3, 8:10] = 2
    native[5, 0, 1:3, 5:7] = 150_000
    before = native.copy()
    expected_mapping = {7: 1, wide: 2, 2: 3, 150_000: 4}
    expected = np.zeros(native.shape, dtype=np.uint16)
    for external, stored in expected_mapping.items():
        expected[native == external] = stored

    tracker, results, sources = experiment(tmp_path, native, directory=True)
    source_bytes = [path.read_bytes() for path in sources]
    if stream:
        def frames():
            frame = np.empty_like(native[0])
            for t, source in enumerate(native):
                frame[:] = source
                yield frame
                np.testing.assert_array_equal(frame, source)
                assert not (results / f"{t + 10}.npy").exists()
                assert not (results / "metadata.json").exists()
        observations = frames()
        axes = "ZYX"
    else:
        observations = native
        axes = "TZYX"

    with (patch.object(tracker, "segment", side_effect=AssertionError("inference")),
          patch.object(tracker, "track", side_effect=AssertionError("tracking")),
          patch.object(tracker, "load", side_effect=AssertionError("reopening"))):
        assert tracker.import_segmentation(observations, label_scope="track", axes=axes) == expected_mapping

    paths = [results / f"{t}.npy" for t in range(10, 17)]
    assert set(results.glob("*.npy")) == set(paths)
    assert load_metadata(str(results)).source["source_indices"] == list(range(10, 17))
    saved = [np.load(path) for path in paths]
    assert all(raster.dtype == np.uint16 for raster in saved)
    np.testing.assert_array_equal(saved, expected)

    reopened = cellSegTrack(str(sources[0].parent), str(results), batch_args={"name_format": "frame{:04d}"})
    reopened.load(batch_args={"batch_size": 7, "batch_overlap": 0})
    check_reopened_masks(reopened, expected)
    assert {cell.label + 1: (list(cell.times), [list(zs) for zs in cell.zs]) for cell in reopened.jitcells} == {
        1: ([0, 4], [[0, 2], [0, 2]]), 2: ([0, 1], [[1], [1]]),
        3: ([1, 4, 6], [[2], [2], [2]]), 4: ([5], [[0]]),
    }
    assert not reopened.mitotic_events and not reopened.apoptotic_events

    reopened.load(batch_args={"batch_size": 2, "batch_overlap": 0})
    batches = [[0, 1], [2, 3], [4, 5], [6]]
    assert reopened.batch_all_rounds_times == batches
    for batch in (2, 1, 3, 0):
        reopened.set_batch(batch_number=batch, plotting=False)
        assert reopened.batch_times_list_global == batches[batch]
        check_reopened_masks(reopened, expected[batches[batch]])
    np.testing.assert_array_equal([np.load(path) for path in paths], expected)
    np.testing.assert_array_equal(native, before)
    assert [path.read_bytes() for path in sources] == source_bytes


@pytest.mark.parametrize("label_scope, mapping, stored", [
    ("plane", [[{7: 1}, {7: 2}], [{7: 3}, {7: 4}]], [[1, 2], [3, 4]]),
    ("stack", [{7: 1}, {7: 2}], [[1, 1], [2, 2]]),
    ("track", {7: 1}, [[1, 1], [1, 1]]),
])
def test_import_track_scope_compared_with_plane_and_stack(tmp_path, label_scope, mapping, stored):
    native = np.full((2, 2, 4, 5), 7, dtype=np.uint16)
    tracker, results, sources = experiment(tmp_path, native)
    assert tracker.import_segmentation(native, label_scope=label_scope) == mapping
    expected = np.empty(native.shape, dtype=np.uint16)
    expected[:] = np.array(stored)[:, :, None, None]
    np.testing.assert_array_equal([np.load(results / f"{t}.npy") for t in range(2)], expected)
    reopened = cellSegTrack(str(sources[0]), str(results))
    reopened.load()
    check_reopened_masks(reopened, expected)


@pytest.mark.parametrize("dtype, pixels, background, mapping, stored", [
    (np.uint8, [[0, 7], [0, 7]], 0, {7: 1}, [[0, 1], [0, 1]]),
    (np.uint8, [[0, 7], [7, 0]], None, {0: 1, 7: 2}, [[1, 2], [2, 1]]),
    (np.uint8, [[0, 255], [7, 0]], 255, {0: 1, 7: 2}, [[1, 0], [2, 1]]),
    (np.int16, [[0, -1], [7, 0]], -1, {0: 1, 7: 2}, [[1, 0], [2, 1]]),
    (np.uint8, [[0, 255], [255, 0]], -1, {0: 1, 255: 2}, [[1, 2], [2, 1]]),
    (np.uint64, [[0, 2**64 - 1], [2**64 - 2, 0]], np.uint64(2**64 - 2),
     {0: 1, 2**64 - 1: 2}, [[1, 2], [0, 1]]),
    (np.uint8, [[255, 255], [255, 255]], 255, {}, [[0, 0], [0, 0]]),
])
def test_import_track_scope_background(tmp_path, dtype, pixels, background, mapping, stored):
    native = np.array(pixels, dtype=dtype).reshape(2, 1, 1, 2)
    tracker, results, sources = experiment(tmp_path, native)
    assert tracker.import_segmentation(native[:, 0], label_scope="track", background_label=background) == mapping
    expected = np.array(stored, dtype=np.uint16).reshape(native.shape)
    np.testing.assert_array_equal([np.load(results / f"{t}.npy") for t in range(2)], expected)
    if not mapping:
        reopened = cellSegTrack(str(sources[0]), str(results))
        reopened.load()
        check_reopened_masks(reopened, expected)


@pytest.mark.parametrize("overflow", [False, True])
def test_import_track_scope_global_capacity(tmp_path, overflow):
    count = MAX_CELL_LABEL + 1
    ids = np.arange(1, count + 1, dtype=np.uint64) * 1000
    native = np.zeros((3, 1, 256, 256), dtype=np.uint64)
    native[0].flat[:count] = ids
    native[1].flat[1:] = ids[::-1]
    native[2, 0, 1, 1] = ids[-1]
    if overflow:
        native[2, 0, 1, 2] = 2**64 - 1
    tracker, results, _ = experiment(tmp_path, native)

    if overflow:
        with pytest.raises(OverflowError, match="Maximum cell label capacity"):
            tracker.import_segmentation(native, label_scope="track")
        assert sorted(path.name for path in results.iterdir()) == ["backup"]
    else:
        mapping = tracker.import_segmentation(native, label_scope="track")
        assert mapping == {i * 1000: i for i in range(1, count + 1)}
        expected = np.zeros(native.shape, dtype=np.uint16)
        expected[0].flat[:count] = np.arange(1, count + 1, dtype=np.uint16)
        expected[1].flat[1:] = expected[0].ravel()[:count][::-1]
        expected[2, 0, 1, 1] = count
        np.testing.assert_array_equal([np.load(results / f"{t}.npy") for t in range(3)], expected)


@pytest.mark.parametrize("failure", ["missing", "excess", "negative", "existing", "boolean", "float"])
def test_import_track_scope_leaves_destination_intact(tmp_path, failure):
    native = np.zeros((2, 2, 4, 5), dtype=np.int16)
    tracker, results, _ = experiment(tmp_path, native)
    if failure == "missing":
        with pytest.raises(ValueError, match="Missing segmentation for observation 1"):
            tracker.import_segmentation([native[0]], label_scope="track", background_label=-1)
    elif failure == "excess":
        with pytest.raises(ValueError, match="More segmentation observations"):
            tracker.import_segmentation([native[0], native[1], native[1]], label_scope="track")
    elif failure == "negative":
        native[1, 1, 0, 0] = -2
        with pytest.raises(ValueError, match="observation 1 contains negative labels"):
            tracker.import_segmentation(native, label_scope="track", background_label=-1)
    elif failure == "existing":
        path = results / "0.npy"
        path.write_bytes(b"previous result")
        with pytest.raises(FileExistsError, match="fresh results directory"):
            tracker.import_segmentation(native, label_scope="track")
        assert path.read_bytes() == b"previous result"
        assert sorted(path.name for path in results.iterdir()) == ["0.npy", "backup"]
        return
    else:
        background = True if failure == "boolean" else 0.0
        with pytest.raises(TypeError, match="background_label must be an integer or None"):
            tracker.import_segmentation(native, label_scope="track", background_label=background)
    assert sorted(path.name for path in results.iterdir()) == ["backup"]
