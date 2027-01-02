from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack import celltrack
from qlivecell.celltrack.core.tools.save_tools import read_split_times, save_metadata, substitute_labels


SHAPE = (2, 8, 12)


@pytest.fixture
def saved_movie(tmp_path):
    source = tmp_path / "images"
    source.mkdir()
    rasters = np.zeros((5, *SHAPE), dtype=np.uint16)
    rasters[:, :, 2:5, 2:5] = 1
    rasters[:, :, 5:7, 8:10] = 2
    rasters[:, 0, 3, 3] = 0

    for t, frame in enumerate(rasters):
        image = np.where(frame, 50, 1).astype(np.uint16)
        tifffile.imwrite(source / f"frame{10 + t:04d}.tif", image,
                         photometric="minisblack", metadata={"axes": "ZYX"})
    results = tmp_path / "results"
    tracker = cellSegTrack(
        str(source), str(results),
        batch_args={"batch_size": 2, "batch_overlap": 0, "name_format": "frame{:04d}"},
        tracking_args={"distance_th": 4, "distance_th_units": "px", "z_th_units": "planes"},
    )
    paths = [results / f"{index}.npy" for index in tracker.source_indices]
    for path, frame in zip(paths, rasters):
        np.save(path, frame)
    save_metadata(tracker.metadata, tracker.path_to_save)
    return tracker, paths, rasters


def saved_files(root):
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


def assert_shape_error(error, path, shape):
    assert str(error.value) == f"{path}: expected label raster shape {SHAPE}, got {shape}."


@pytest.mark.parametrize("shape", [
    pytest.param((1, 8, 12), id="wrong-z"),
    pytest.param((2, 7, 12), id="wrong-y"),
    pytest.param((2, 8, 13), id="wrong-x"),
    pytest.param((8, 12), id="missing-z-axis"),
    pytest.param((1, 2, 8, 12), id="extra-axis"),
    pytest.param((2, 12, 8), id="swapped-y-x"),
    pytest.param((1, 6, 9), id="smaller"),
    pytest.param((3, 9, 15), id="larger"),
])
def test_load_rejects_consistently_wrong_shapes(tmp_path, saved_movie, shape):
    tracker, paths, _ = saved_movie
    for path in paths:
        raster = np.zeros(shape, dtype=np.uint16)
        raster.flat[1] = 1
        np.save(path, raster)
    before = saved_files(tmp_path)

    with patch.object(celltrack, "extract_unique_labels_T",
                      side_effect=AssertionError("indexed an invalid batch")):
        with pytest.raises(ValueError) as error:
            tracker.load()
    assert_shape_error(error, paths[0], shape)
    assert saved_files(tmp_path) == before


def test_reopening_rejects_corruption_in_final_batch(tmp_path, saved_movie):
    tracker, paths, rasters = saved_movie
    invalid = rasters[-1, :, :, :9]
    np.save(paths[-1], invalid)
    before = saved_files(tmp_path)

    with pytest.raises(ValueError) as error:
        tracker.load()
    assert_shape_error(error, paths[-1], invalid.shape)
    assert saved_files(tmp_path) == before


@pytest.mark.parametrize("t", [0, 4], ids=["first-pair", "later-read"])
def test_track_rejects_broadcastable_shapes_before_writing(tmp_path, saved_movie, t):
    tracker, paths, rasters = saved_movie
    np.save(paths[1], np.array([0, 2, 1], dtype=np.uint16)[rasters[1]])
    invalid = rasters[t, :, :1, :1]
    np.save(paths[t], invalid)
    before = saved_files(tmp_path)

    with pytest.raises(ValueError) as error:
        tracker.track()
    assert_shape_error(error, paths[t], invalid.shape)
    assert saved_files(tmp_path) == before


@pytest.mark.parametrize("save_current", [False, True])
@pytest.mark.parametrize("pending", [False, True])
def test_navigation_rejects_invalid_batch_before_saving(tmp_path, saved_movie, save_current, pending):
    tracker, paths, rasters = saved_movie
    tracker.load()
    changes = np.array([[0, 1], [1, 0]], dtype=np.uint16)
    if pending:
        tracker.label_correspondance_T_subs[2] = changes
    # The invalid file has no substitution. A valid earlier destination may have one.
    invalid = rasters[3, :, :, :9]
    np.save(paths[3], invalid)
    tracker.nactions += 1
    before = saved_files(tmp_path)

    with patch.object(np, "load", wraps=np.load) as reads:
        with pytest.raises(ValueError) as error:
            tracker.set_batch(batch_number=1, plotting=False, update_labels=save_current)
    assert_shape_error(error, paths[3], invalid.shape)
    assert len(reads.call_args_list) == (4 if save_current else 2)
    assert all(call.kwargs["mmap_mode"] == "r" for call in reads.call_args_list)
    assert tracker.batch_number == 0
    assert tracker.batch_times_list_global == [0, 1]
    assert tracker.label_correspondance_T_subs[2].tolist() == (changes.tolist() if pending else [])
    assert saved_files(tmp_path) == before


def test_navigation_rejects_invalid_raster_in_current_batch(tmp_path, saved_movie):
    tracker, paths, rasters = saved_movie
    tracker.load()
    invalid = rasters[1, :, :, :9]
    np.save(paths[1], invalid)
    before = saved_files(tmp_path)

    with pytest.raises(ValueError) as error:
        tracker.set_batch(batch_number=1, plotting=False, update_labels=True)
    assert_shape_error(error, paths[1], invalid.shape)
    assert tracker.batch_number == 0
    assert saved_files(tmp_path) == before


def test_init_batch_cells_rejects_shape_before_reconstructing(saved_movie):
    tracker, paths, rasters = saved_movie
    tracker.load()
    invalid = rasters[0, :1]
    np.save(paths[0], invalid)

    with patch.object(celltrack, "extract_jitcells_from_label_stack",
                      side_effect=AssertionError("reconstructed an invalid batch")):
        with pytest.raises(ValueError) as error:
            tracker.init_batch_cells()
    assert_shape_error(error, paths[0], invalid.shape)


def test_substitution_validates_all_affected_shapes_before_writing(tmp_path, saved_movie):
    tracker, paths, rasters = saved_movie
    invalid = rasters[3, :, :, :9]
    np.save(paths[3], invalid)
    changes = [[], [[0, 1], [1, 0]], [], [[0, 1]], []]
    before = saved_files(tmp_path)

    with patch.object(np, "load", wraps=np.load) as reads:
        with pytest.raises(ValueError) as error:
            substitute_labels(0, 5, tracker.path_to_save, changes, tracker.source_indices,
                              expected_shape=SHAPE)
    assert_shape_error(error, paths[3], invalid.shape)
    assert [call.args[0] for call in reads.call_args_list] == [str(paths[1]), str(paths[3])]
    assert all(call.kwargs["mmap_mode"] == "r" for call in reads.call_args_list)
    assert saved_files(tmp_path) == before


@pytest.mark.parametrize("off_batch", [0, 4], ids=["earlier-pending", "later"])
def test_flush_rejects_invalid_off_batch_raster_before_saving(tmp_path, saved_movie, off_batch):
    tracker, paths, rasters = saved_movie
    tracker.load()
    tracker.set_batch(batch_number=1, plotting=False)
    changes = np.array([[0, 1], [1, 0]], dtype=np.uint16)
    tracker.label_correspondance_T_subs[off_batch] = changes
    invalid = rasters[off_batch, :, :, :9]
    np.save(paths[off_batch], invalid)
    tracker.nactions += 1
    before = saved_files(tmp_path)

    with pytest.raises(ValueError) as error:
        tracker.update_labels_batches()
    assert_shape_error(error, paths[off_batch], invalid.shape)
    assert tracker.label_correspondance_T_subs[off_batch].tolist() == changes.tolist()
    assert saved_files(tmp_path) == before


def test_valid_tracking_navigation_and_flush_preserve_geometry(tmp_path, saved_movie):
    tracker, paths, rasters = saved_movie
    source = saved_files(tmp_path / "images")
    swapped = np.array([0, 2, 1], dtype=np.uint16)
    np.save(paths[1], swapped[rasters[1]])

    tracker.track()
    paths = [Path(tracker.path_to_save) / path.name for path in paths]
    np.testing.assert_array_equal([np.load(path) for path in paths], rasters)
    tracker.load()
    tracker.label_correspondance_T_subs[2] = np.array([[0, 1], [1, 0]], dtype=np.uint16)
    tracker.set_batch(batch_number=1, plotting=False)
    np.testing.assert_array_equal(np.load(paths[2]), swapped[rasters[2]])
    for cell in tracker.jitcells:
        for z, mask in zip(cell.zs[0], cell.masks[0]):
            y, x = np.where(swapped[rasters[2, z]] == cell.label + 1)
            np.testing.assert_array_equal(mask, np.column_stack((x, y)))
    tracker.update_labels_batches()

    np.testing.assert_array_equal([np.load(path) > 0 for path in paths], rasters > 0)
    assert saved_files(tmp_path / "images") == source


def test_generic_label_reader_accepts_unassociated_shapes(tmp_path):
    frame = np.ones((1, 2, 3), dtype=np.uint16)
    np.save(tmp_path / "10.npy", frame)
    np.testing.assert_array_equal(read_split_times(str(tmp_path), [10], extension=".npy"), [frame])
