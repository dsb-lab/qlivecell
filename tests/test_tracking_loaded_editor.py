from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack import celltrack
from qlivecell.celltrack.core.tools.save_tools import load_metadata

from test_empty_batch_propagation import pending
from test_temporal_merge import annotations, cell_state
from test_tracking_trackastra import Backend, graph_from_endpoints, runtime_model


EDITOR_ERROR = (
    r"^This object has a loaded editable batch\. To retrack, use a fresh cellSegTrack "
    r"object and a separate results folder containing a copy of the uncurated segmentation\.$"
)


@pytest.fixture
def moving_cell(tmp_path):
    masks = np.zeros((2, 1, 12, 16), dtype=np.uint16)
    masks[0, 0, 2:6, 2:6] = 4
    masks[1, 0, 2:6, 3:7] = 7
    masks[0, 0, 3, 3] = masks[1, 0, 3, 4] = 0
    source = tmp_path / "source.tif"
    tifffile.imwrite(source, masks, photometric="minisblack", metadata={"axes": "TZYX"})
    return source, masks


def lap_settings():
    return dict(method="lap", max_lateral_displacement=2., max_axial_displacement=0,
                lateral_distance_units="px", axial_distance_units="planes", unmatched_cost=.5)


def segmentation_from_image(volume):
    return volume[:, 0]


def result_files(path):
    return {p.relative_to(path): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in path.rglob("*") if p.is_file()}


def editor_state(obj):
    return (
        cell_state(obj), annotations(obj), list(obj.blocked_cells), obj.nactions,
        pending(obj.label_correspondance_T), pending(obj.label_correspondance_T_subs),
        obj.batch_number, list(obj.batch_times_list_global), obj.hyperstack.tobytes(),
        obj._masks_stack.tobytes(), obj._outlines_stack.tobytes(),
    )


def assert_tracking_refused(obj, results):
    before = result_files(results)
    state = editor_state(obj)
    cells = obj.jitcells
    selected = obj.jitcells_selected
    with patch.object(celltrack, "load_metadata", side_effect=AssertionError("read saved metadata")):
        with pytest.raises(ValueError, match=EDITOR_ERROR):
            obj.track()

    assert result_files(results) == before
    assert editor_state(obj) == state
    assert obj.jitcells is cells and obj.jitcells_selected is selected


@pytest.mark.parametrize("method", ["greedy", "hungarian", "lap", "trackastra"])
def test_track_refuses_loaded_editable_batch(tmp_path, moving_cell, method):
    source, masks = moving_cell
    results = tmp_path / "results"
    args = {"method": method}
    if method == "greedy":
        args["lateral_distance_units"] = "px"
    elif method == "hungarian":
        args.update(lateral_distance_units="px", cost_weights={"distance": 1.})
    elif method == "lap":
        args = lap_settings()
    else:
        backend = Backend(3, graph_from_endpoints([((0, 1), (1, 2))]))
        args["model"] = runtime_model(backend)

    obj = cellSegTrack(source, str(results), tracking_args=args)
    obj.import_segmentation(masks, label_scope="stack", axes="TZYX")
    obj.load()
    assert len(obj.jitcells) == 2

    assert_tracking_refused(obj, results)
    if method == "trackastra":
        assert backend.calls == []


def test_track_refuses_loaded_empty_batch(tmp_path, moving_cell):
    source, masks = moving_cell
    masks[0] = 0
    results = tmp_path / "results"
    obj = cellSegTrack(source, str(results), tracking_args=lap_settings(),
                       batch_args={"batch_size": 1, "batch_overlap": 0})
    obj.import_segmentation(masks, label_scope="stack", axes="TZYX")
    obj.load()
    assert obj.batch_times_list_global == [0] and len(obj.jitcells) == 0
    assert np.load(results / "1.npy").any()

    assert_tracking_refused(obj, results)


def test_standalone_segmentation_refuses_loaded_empty_batch(tmp_path, moving_cell):
    source, masks = moving_cell
    results = tmp_path / "results"
    detected = []

    def predict(volume):
        labels = segmentation_from_image(volume)
        detected.append(labels)
        return labels

    obj = cellSegTrack(source, str(results), tracking_args=lap_settings(),
                       batch_args={"batch_size": 1, "batch_overlap": 0},
                       segmentation_args={"method": "custom3D", "model": predict})
    saved = masks.copy()
    saved[0] = 0
    assert masks[0].any()
    obj.import_segmentation(saved, label_scope="stack", axes="TZYX")
    obj.load()
    assert obj._editable_batch_loaded and obj.batch_times_list_global == [0]
    assert len(obj.jitcells) == 0 and obj.nactions == 0

    before = result_files(results)
    paths = sorted(tmp_path.rglob("*"))
    selection = (obj.path_to_save, obj.path_to_backup)
    state = editor_state(obj)
    cells, selected, metadata = obj.jitcells, obj.jitcells_selected, obj.metadata
    message = r"loaded editable batch\. Use a fresh cellSegTrack object for standalone segmentation"
    with patch.object(obj, "_new_result", wraps=obj._new_result) as drafts:
        with pytest.raises(ValueError, match=message):
            obj.segment()

    drafts.assert_not_called()
    assert detected == []
    assert result_files(results) == before and sorted(tmp_path.rglob("*")) == paths
    assert (obj.path_to_save, obj.path_to_backup) == selection
    assert obj._editable_batch_loaded and not obj._result_draft_active
    assert editor_state(obj) == state
    assert obj.jitcells is cells and obj.jitcells_selected is selected and obj.metadata is metadata


@pytest.mark.parametrize("save_current_batch", [False, True])
def test_track_preserves_annotations_and_pending_edits(tmp_path, save_current_batch):
    masks = np.zeros((5, 1, 12, 16), dtype=np.uint16)
    masks[:, 0, 2:5, 2:5] = 1
    masks[1:, 0, 6:9, 8:11] = 2
    source = tmp_path / "source.tif"
    tifffile.imwrite(source, masks, photometric="minisblack", metadata={"axes": "TZYX"})

    results = tmp_path / "results"
    obj = cellSegTrack(source, str(results), tracking_args=lap_settings(),
                       batch_args={"batch_size": 3, "batch_overlap": 1})
    obj.import_segmentation(masks, label_scope="track", axes="TZYX")
    obj.load()
    obj.apoptosis([[1, 0, 2]])
    obj.mito_cells = [[0, 0, 0], [0, 0, 1], [1, 0, 1]]
    obj.mitosis()
    assert obj.mitotic_events and obj.apoptotic_events
    assert pending(obj.label_correspondance_T)
    if save_current_batch:
        obj.update_labels(backup=False)
        assert not pending(obj.label_correspondance_T)
        assert pending(obj.label_correspondance_T_subs)

    assert_tracking_refused(obj, results)


@pytest.mark.parametrize("start", ["segment", "import"])
def test_track_before_loading_saved_segmentation(tmp_path, moving_cell, start):
    source, masks = moving_cell
    results = tmp_path / "results"
    obj = cellSegTrack(
        source, str(results), tracking_args=lap_settings(),
        segmentation_args={"method": "custom3D", "model": segmentation_from_image},
    )
    if start == "segment":
        obj.segment()
        assert len(obj.jitcells) == 1
    else:
        obj.import_segmentation(masks, label_scope="stack", axes="TZYX")

    obj.track()
    results = Path(obj.path_to_save)
    obj.load()
    (cell,) = obj.jitcells
    assert list(cell.times) == [0, 1]
    for t, frame in enumerate(masks):
        np.testing.assert_array_equal(np.load(results / f"{t}.npy"), frame > 0)
        np.testing.assert_array_equal(cell.masks[t][0][:, ::-1], np.argwhere(frame[0] > 0))


def test_run_twice_tracks_with_new_settings_and_reopens(tmp_path, moving_cell):
    source, masks = moving_cell
    results = tmp_path / "results"
    obj = cellSegTrack(
        source, str(results), tracking_args=lap_settings(),
        segmentation_args={"method": "custom3D", "model": segmentation_from_image},
    )

    obj.run()
    (cell,) = obj.jitcells
    assert list(cell.times) == [0, 1]
    np.testing.assert_array_equal(np.load(results / "1.npy"), masks[1] > 0)

    # Settings are resolved at construction. Adjust the resolved limit for this test.
    obj._track_args["max_lateral_displacement"] = 0.5
    obj.run()

    results = Path(obj.path_to_save)
    assert {cell.label: list(cell.times) for cell in obj.jitcells} == {0: [0], 1: [1]}
    np.testing.assert_array_equal(np.load(results / "0.npy"), masks[0] > 0)
    np.testing.assert_array_equal(np.load(results / "1.npy"), 2 * (masks[1] > 0))
    assert load_metadata(str(results)).args["track_args"]["max_lateral_displacement"] == 0.5
    assert_tracking_refused(obj, results)


def test_failed_rerun_does_not_allow_direct_tracking(tmp_path, moving_cell):
    source, _ = moving_cell
    results = tmp_path / "results"
    obj = cellSegTrack(
        source, str(results), tracking_args=lap_settings(),
        segmentation_args={"method": "custom3D", "model": segmentation_from_image},
    )
    obj.run()

    with patch.object(obj, "_track_sequence", side_effect=RuntimeError("tracking failed")):
        with pytest.raises(RuntimeError, match="tracking failed"):
            obj.run()

    assert_tracking_refused(obj, results)
