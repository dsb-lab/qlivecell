from datetime import datetime, timezone
from pathlib import Path
from stat import S_IMODE, S_IWUSR
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack import celltrack
from qlivecell.celltrack.core.tools.save_tools import load_metadata, save_metadata
from qlivecell.celltrack.core.tracking.tracking import fill_tracking_args

from test_tracking_trackastra import Backend, Graph, runtime_model


INDICES = [31, 32, 33]
BATCH = dict(name_format="t{:04d}", batch_size=3, batch_overlap=1)
CALIBRATION = dict(voxel_size_um=[1.6, .4, .7], elapsed_times_s=[0., 2., 8.])


@pytest.fixture
def acquisition(tmp_path):
    # TRACK-FINAL's two-plane directory and exact mask geometry.
    source = tmp_path / "acquisition"
    source.mkdir()
    labels = np.zeros((3, 2, 18, 24), dtype=np.uint16)
    for t, frame in enumerate(labels):
        frame[:, 2:7, 3+t:8+t] = 1 if t == 0 else 2
        frame[0, 4, 5+t] = 0
        frame[0, 9, 5+t] = 1 if t == 0 else 2
        frame[:, 11:15, 16:20] = 2 if t == 0 else 1
        tifffile.imwrite(source / f"t{INDICES[t]:04d}.tif", frame * 100, photometric="minisblack",
                         metadata={"axes": "ZYX"})
    return source, labels


def predict_labels(volume):
    return volume[:, 0] // 100


def experiment(source, results, method="lap", limit=2., *, combined=False, model=predict_labels):
    if method == "trackastra":
        tracking = dict(method=method, model=runtime_model(Backend(3, Graph())))
    elif method == "hungarian":
        tracking = dict(method=method, cost_weights={"distance": 1.},
                        lateral_distance_units="px", axial_distance_units="planes")
    else:
        tracking = dict(method=method, max_lateral_displacement=limit, max_axial_displacement=1,
                        lateral_distance_units="px", axial_distance_units="planes")
        if method == "lap":
            tracking["unmatched_cost"] = .5
    settings = dict(method="custom3D", model=model)
    if combined:
        sources = [dict(settings, name="first", input_channels=[0]),
                   dict(settings, name="second", model=predict_labels, input_channels=[0])]
        operations = dict(method="complementary", inputs=["first", "second"], output="final", overlap_threshold=.5)
        return cellSegTrack(source, results, batch_args=BATCH, calibration=CALIBRATION, tracking_args=tracking,
                            analysis_channel=0, segmentation_args=sources, combined_segmentation_args=operations)
    return cellSegTrack(source, results, batch_args=BATCH, calibration=CALIBRATION, tracking_args=tracking,
                        segmentation_args=settings)


def snapshot(folder):
    return {path.relative_to(folder): (path.read_bytes(), path.stat().st_mtime_ns, path.stat().st_ino)
            for path in folder.rglob("*") if path.is_file()}


def rasters(folder):
    return [np.load(folder / f"{index}.npy") for index in INDICES]


def assert_masks(expected, actual):
    for original, tracked in zip(expected, actual, strict=True):
        assert original.shape == tracked.shape and tracked.dtype == np.uint16
        np.testing.assert_array_equal(original == 0, tracked == 0)
        assert len(np.unique(original)) == len(np.unique(tracked))
        for value in np.unique(original[original > 0]):
            mask = original == value
            np.testing.assert_array_equal(tracked == tracked[mask][0], mask)


def save_parent(source, parent, labels, curated):
    initial = experiment(source, parent)
    initial.import_segmentation(labels, axes="TZYX", label_scope="stack")
    if curated:
        metadata = load_metadata(parent)
        metadata.mito_cells = [[[0, 0], [2, 1], [3, 1]]]
        metadata.apo_cells = [[4, 2]]
        metadata.blocked_cells = [0]
        # TRACK-FINAL showed the saved count may reset on reopening.
        metadata.nactions = 0
        save_metadata(metadata, parent)


@pytest.mark.parametrize("method", ["greedy", "hungarian", "lap", "trackastra"])
@pytest.mark.parametrize("curated", [False, True])
def test_track_creates_independent_result(tmp_path, acquisition, method, curated):
    source, labels = acquisition
    parent = tmp_path / "detections"
    save_parent(source, parent, labels, curated)
    # Historical result folders can lack a backup directory.
    (parent / "backup").rmdir()
    before = snapshot(parent)
    raw = snapshot(source)
    obj = experiment(source, parent, method)
    obj.track()
    child = Path(obj.path_to_save)
    assert child.parent == parent.parent and child.name.startswith("detections-")
    assert snapshot(parent) == before and not (parent / "backup").exists()
    assert snapshot(source) == raw and not list(child.rglob("*.tif"))
    assert_masks(rasters(parent), rasters(child))
    for index in INDICES:
        assert (child / f"{index}.npy").stat().st_ino != (parent / f"{index}.npy").stat().st_ino
    metadata = load_metadata(child)
    original = load_metadata(parent)
    assert metadata.source == original.source
    assert metadata.calibration == original.calibration
    assert metadata.args["track_args"]["method"] == method
    assert not (metadata.mito_cells or metadata.apo_cells or metadata.blocked_cells)
    if method == "trackastra":
        assert metadata.args["track_args"]["model_provenance"] == obj._trackastra_model.provenance()
    reopened = cellSegTrack(source, child, batch_args=BATCH)
    reopened.load()
    assert Path(reopened.path_to_save) == child
    assert_masks(labels, rasters(child))
    assert snapshot(parent) == before


@pytest.mark.parametrize("kind", ["curated", "partial", "uncurated"])
def test_run_uses_sibling_for_any_populated_destination(tmp_path, acquisition, kind):
    source, labels = acquisition
    parent = tmp_path / "results"
    save_parent(source, parent, labels, kind == "curated")
    if kind == "partial":
        (parent / "metadata.json").unlink()
        (parent / "32.npy").unlink()
    before = snapshot(parent)
    obj = experiment(source, parent)
    obj.run()
    assert Path(obj.path_to_save).name.startswith("results-")
    assert obj._editable_batch_loaded
    assert_masks(labels, rasters(Path(obj.path_to_save)))
    assert snapshot(parent) == before


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("kind", ["empty", "uncurated", "curated", "partial"])
def test_standalone_segmentation_selects_a_fresh_result(tmp_path, acquisition, combined, kind):
    source, labels = acquisition
    destination = tmp_path / "results"
    if kind == "empty":
        destination.mkdir()
    else:
        save_parent(source, destination, labels, kind == "curated")
        if kind == "partial":
            (destination / "metadata.json").unlink()
            (destination / "32.npy").unlink()
    before = snapshot(destination)
    source_before = snapshot(source)
    obj = experiment(source, destination, combined=combined)

    obj.segment()

    selected = Path(obj.path_to_save)
    if kind == "empty":
        assert selected == destination
    else:
        assert selected.parent == destination.parent and selected.name.startswith("results-")
        assert snapshot(destination) == before
    assert Path(obj.path_to_backup) == selected / "backup"
    assert_masks(labels, rasters(selected))
    metadata = load_metadata(selected)
    assert not (metadata.mito_cells or metadata.apo_cells or metadata.blocked_cells)
    assert metadata.source["source_indices"] == INDICES
    assert snapshot(source) == source_before
    assert not obj._result_draft_active and not list(tmp_path.glob(".qlivecell-result-*"))


@pytest.mark.parametrize("combined", [False, True])
def test_segmentation_failure_after_first_raster_restores_destination(tmp_path, acquisition, combined):
    source, labels = acquisition
    parent = tmp_path / "results"
    save_parent(source, parent, labels, curated=True)
    before = snapshot(parent)
    calls = []

    def fail_on_second_observation(volume):
        calls.append(True)
        if len(calls) == 2:
            draft = Path(obj.path_to_save)
            assert draft != parent
            [first_raster] = draft.rglob("31.npy")
            np.testing.assert_array_equal(np.load(first_raster) > 0, labels[0] > 0)
            raise OSError("injected segmentation failure")
        return volume[:, 0] // 100

    obj = experiment(source, parent, combined=combined, model=fail_on_second_observation)
    parent_metadata = obj.metadata
    failure = RuntimeError if combined else OSError
    with pytest.raises(failure) as raised:
        obj.segment()
    error = raised.value.__cause__ if combined else raised.value
    assert str(error) == "injected segmentation failure"
    assert Path(obj.path_to_save) == parent and Path(obj.path_to_backup) == parent / "backup"
    assert obj.metadata is parent_metadata and not obj._result_draft_active
    assert snapshot(parent) == before
    assert {path.name for path in tmp_path.iterdir()} == {"acquisition", "results"}


@pytest.mark.parametrize("combined", [False, True])
def test_segment_and_track_publish_two_results_while_run_publishes_one(tmp_path, acquisition, combined):
    source, labels = acquisition
    segmented = tmp_path / "segmentation"
    experiment_obj = experiment(source, segmented, combined=combined)
    experiment_obj.segment()
    assert Path(experiment_obj.path_to_save) == segmented
    before = snapshot(segmented)
    experiment_obj.track()
    tracked = Path(experiment_obj.path_to_save)
    assert tracked != segmented
    assert snapshot(segmented) == before
    assert_masks(labels, rasters(tracked))
    assert {path for path in tmp_path.iterdir() if path != source} == {segmented, tracked}

    run_result = tmp_path / "run"
    run_obj = experiment(source, run_result, combined=combined)
    with patch.object(run_obj, "_new_result", wraps=run_obj._new_result) as drafts:
        run_obj.run()
    drafts.assert_called_once_with(reuse_empty=True)
    assert Path(run_obj.path_to_save) == run_result and run_obj._editable_batch_loaded
    assert {path for path in tmp_path.iterdir() if path != source} == {segmented, tracked, run_result}
    for independent, combined_result in zip(rasters(tracked), rasters(run_result), strict=True):
        np.testing.assert_array_equal(independent, combined_result)


def test_tracking_relabels_writable_copies_of_read_only_parent_rasters(tmp_path, acquisition):
    source, labels = acquisition
    parent = tmp_path / "results"
    save_parent(source, parent, labels, curated=True)
    for path in parent.glob("*.npy"):
        path.chmod(0o444)
    parent_bytes = snapshot(parent)
    parent_modes_and_stamps = {path: (S_IMODE(path.stat().st_mode), path.stat().st_mtime_ns, path.stat().st_ctime_ns)
                               for path in parent.iterdir() if path.is_file()}
    original_masks = rasters(parent)
    obj = experiment(source, parent)

    obj.track()

    child = Path(obj.path_to_save)
    tracked_masks = rasters(child)
    assert child != parent and any(not np.array_equal(a, b) for a, b in zip(original_masks, tracked_masks))
    assert_masks(original_masks, tracked_masks)
    for index in INDICES:
        original = parent / f"{index}.npy"
        copied = child / original.name
        assert S_IMODE(original.stat().st_mode) == 0o444
        assert copied.stat().st_mode & S_IWUSR
        assert copied.stat().st_ino != original.stat().st_ino
    assert snapshot(parent) == parent_bytes
    assert {path: (S_IMODE(path.stat().st_mode), path.stat().st_mtime_ns, path.stat().st_ctime_ns)
            for path in parent.iterdir() if path.is_file()} == parent_modes_and_stamps


def test_run_twice_reopens_the_result_for_each_configuration(tmp_path, acquisition):
    source, labels = acquisition
    parent = tmp_path / "results"
    parent.mkdir()
    obj = experiment(source, parent)
    obj.run()
    assert Path(obj.path_to_save) == parent
    first = snapshot(parent)
    first_id = [int(frame[0, 2, 3+t]) for t, frame in enumerate(rasters(parent))]
    assert len(set(first_id)) == 1
    obj._track_args = fill_tracking_args(dict(obj._track_args, max_lateral_displacement=.5))
    obj.run()
    child = Path(obj.path_to_save)
    second_id = [int(frame[0, 2, 3+t]) for t, frame in enumerate(rasters(child))]
    assert len(set(second_id)) == 3 and snapshot(parent) == first
    assert obj._editable_batch_loaded and Path(obj.path_to_backup) == child / "backup"
    assert obj.metadata.args["track_args"]["max_lateral_displacement"] == .5
    assert_masks(labels, rasters(child))
    with pytest.raises(ValueError, match="loaded editable batch"):
        obj.track()
    selected = cellSegTrack(source, parent, batch_args=BATCH)
    selected.load()
    assert selected.metadata.args["track_args"]["max_lateral_displacement"] == 2.


@pytest.mark.parametrize("entry", ["run", "track"])
def test_failed_child_is_never_published(tmp_path, acquisition, monkeypatch, entry):
    source, labels = acquisition
    parent = tmp_path / "results"
    save_parent(source, parent, labels, curated=True)
    before = snapshot(parent)
    obj = experiment(source, parent)

    def fail_after_write(*args):
        path = Path(obj.path_to_save)
        assert path != parent
        (path / "32.npy").write_bytes(b"partial tracking write")
        raise OSError("injected tracking failure")

    monkeypatch.setattr(obj, "_track_sequence", fail_after_write)
    with pytest.raises(OSError, match="injected tracking failure"):
        getattr(obj, entry)()
    assert snapshot(parent) == before and Path(obj.path_to_save) == parent
    assert sorted(path.name for path in tmp_path.iterdir()) == ["acquisition", "results"]
    assert not obj._tracking_from_run


def test_incomplete_tracking_parent_is_read_only_on_failure(tmp_path, acquisition):
    source, labels = acquisition
    parent = tmp_path / "results"
    save_parent(source, parent, labels, curated=False)
    (parent / "32.npy").unlink()
    before = snapshot(parent)
    obj = experiment(source, parent)
    with pytest.raises(FileNotFoundError, match="32.npy"):
        obj.track()
    assert snapshot(parent) == before and sorted(p.name for p in tmp_path.iterdir()) == ["acquisition", "results"]


def test_tracking_forks_saved_geometry_without_annotation_actions(tmp_path, acquisition):
    source, labels = acquisition
    parent = tmp_path / "results"
    save_parent(source, parent, labels, curated=False)
    edited = np.load(parent / "32.npy")
    edited[0, 3, 5] = 0
    edited[0, 8, 8] = edited[0, 2, 4]
    np.save(parent / "32.npy", edited)
    metadata = load_metadata(parent)
    assert metadata.nactions == 0 and not (metadata.mito_cells or metadata.apo_cells)
    before = snapshot(parent)

    obj = experiment(source, parent)
    obj.track()

    assert_masks(rasters(parent), rasters(Path(obj.path_to_save)))
    assert snapshot(parent) == before


def test_default_location_and_second_collision(tmp_path, acquisition, monkeypatch):
    source, _ = acquisition

    class FixedClock:
        @staticmethod
        def now(tz):
            return datetime(2027, 1, 2, 2, 48, 0, tzinfo=timezone.utc)

    monkeypatch.setattr(celltrack, "datetime", FixedClock)
    first = experiment(source, None)
    second = experiment(source, None)
    assert Path(first.path_to_save) == tmp_path / "acquisition-results-20270102T024800Z"
    assert Path(second.path_to_save) == tmp_path / "acquisition-results-20270102T024800Z-2"
    first.run()
    second.run()
    assert all((Path(obj.path_to_save) / "31.npy").is_file() for obj in (first, second))
