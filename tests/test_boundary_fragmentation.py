from pathlib import Path

import numpy as np
from numba.typed import List
import pytest

from qlivecell.celltrack.core.dataclasses import MAX_CELL_LABEL
from test_annotation_compaction import mark_mitosis, split_in_time
from test_cell_discontinuities import press
from test_empty_batch_propagation import (
    assert_rasters, close_and_reopen, mark_apoptosis, movie, pending,
)
from test_future_label_lookup import merged_head_with_incoming_continuation
from test_join_cells import tracker
from test_spatial_merge import pick, verify_cells
from test_temporal_merge import annotations, cell_state, select
from test_whole_cell_deletion import delete_whole_cell


def track_movie(labels):
    return movie([{} if label is None else {0: label} for label in labels])


def delete_observations(obj, observations, planes=(1, 2)):
    press(obj.PACP, "d")
    for geometry, time in observations:
        for plane in planes:
            pick(obj, geometry, time, plane)
    press(obj.PACP, "enter")


def assert_effective_rasters(obj, expected):
    verify_cells(obj, expected)
    assert list(obj._labels) == [cell.label for cell in obj.jitcells]
    assert list(obj._labels_selected) == [cell.label for cell in obj.jitcells_selected]
    for time, frame in enumerate(expected):
        if time in obj.batch_times_list_global:
            continue
        stored = np.load(Path(obj.path_to_save) / f"{obj.source_indices[time]}.npy")
        deferred = dict(obj.label_correspondance_T_subs[time].tolist())
        manual = dict(obj.label_correspondance_T[time].tolist())
        actual = stored.copy()
        mapped = []
        for value in np.unique(stored):
            if not value:
                continue
            source = int(value) - 1
            saved = deferred.get(source, source)
            label = manual.get(saved, saved)
            mapped.append(label)
            actual[stored == value] = label + 1
        assert len(mapped) == len(set(mapped)), f"noninjective correspondence at frame {time}"
        np.testing.assert_array_equal(actual, frame, err_msg=f"global frame {time}")

    for value in np.unique(expected):
        if value:
            times = np.flatnonzero(np.any(expected == value, axis=(1, 2, 3)))
            assert np.all(np.diff(times) == 1), f"discontinuous label {int(value) - 1}"


@pytest.mark.parametrize("deleted, labels, tail", [
    pytest.param((3,), (0, 0, 0, None, 1, 1, 1), 1, id="interior"),
    pytest.param((2,), (0, 0, None, 1, 1, 1, 1), 1, id="leading"),
    pytest.param((4,), (0, 0, 0, 0, None, 1, 1), 1, id="trailing"),
    pytest.param((2, 4), (0, 0, None, 1, None, 2, 2), 2, id="both-edges"),
    pytest.param((2, 3), (0, 0, None, None, 1, 1, 1), 1, id="consecutive-leading"),
    pytest.param((3, 4), (0, 0, 0, None, None, 1, 1), 1, id="consecutive-trailing"),
    pytest.param((2, 3, 4), (0, 0, None, None, None, 1, 1), 1, id="retire-all-loaded"),
])
def test_gui_deletion_fragments_a_continuous_track(tracker, deleted, labels, tail):
    initial = track_movie([0] * 7)
    obj = tracker(initial, batch_size=3)
    obj.PACP.batch_scroll(1)
    assert obj.batch_times_list_global == [2, 3, 4]
    assert pending(obj.label_correspondance_T) == pending(obj.label_correspondance_T_subs) == {}

    delete_observations(obj, [(0, time) for time in deleted])

    assert_rasters(obj, initial)
    assert pending(obj.label_correspondance_T) == {5: [[0, tail]], 6: [[0, tail]]}
    expected = track_movie(labels)
    assert_effective_rasters(obj, expected)
    close_and_reopen(obj, expected, ([], []))


def test_gui_deletion_orders_leading_interior_and_trailing_fragments(tracker):
    obj = tracker(track_movie([0] * 11), batch_size=5)
    obj.PACP.batch_scroll(1)
    assert obj.batch_times_list_global == [4, 5, 6, 7, 8]

    delete_observations(obj, [(0, 4), (0, 6), (0, 8)])

    assert pending(obj.label_correspondance_T) == {9: [[0, 3]], 10: [[0, 3]]}
    expected = track_movie([0, 0, 0, 0, None, 1, None, 2, None, 3, 3])
    assert_effective_rasters(obj, expected)
    close_and_reopen(obj, expected, ([], []))


@pytest.mark.parametrize("first, last, deleted", [
    pytest.param(2, 6, 2, id="birth-at-leading-edge"),
    pytest.param(3, 6, 3, id="birth-in-batch"),
    pytest.param(0, 4, 4, id="end-at-trailing-edge"),
    pytest.param(0, 3, 3, id="end-in-batch"),
    pytest.param(2, 4, 2, id="contained-track"),
])
def test_gui_trim_keeps_the_identity(tracker, first, last, deleted):
    initial = track_movie([0 if first <= t <= last else None for t in range(7)])
    obj = tracker(initial, batch_size=3)
    obj.PACP.batch_scroll(1)

    delete_observations(obj, [(0, deleted)])

    assert pending(obj.label_correspondance_T) == {}
    expected = initial.copy()
    expected[deleted] = 0
    assert_effective_rasters(obj, expected)
    close_and_reopen(obj, expected, ([], []))


@pytest.mark.parametrize("whole_cell_command", [False, True], ids=["all-planes", "whole-cell"])
def test_empty_loaded_cell_still_retires_its_future_label(tracker, whole_cell_command):
    obj = tracker(track_movie([None, None, 0, 0, 0, 0, 0]), batch_size=3)
    obj.PACP.batch_scroll(1)
    assert obj.batch_times_list_global == [2, 3, 4]

    if whole_cell_command:
        delete_whole_cell(obj, 0, 3)
    else:
        delete_observations(obj, [(0, time) for time in (2, 3, 4)])

    assert not obj.jitcells
    assert pending(obj.label_correspondance_T) == {5: [[0, 1]], 6: [[0, 1]]}
    assert_effective_rasters(obj, track_movie([None] * 5 + [1, 1]))
    close_and_reopen(obj, track_movie([None] * 5 + [0, 0]), ([], []))


def test_partial_edge_planes_preserve_temporal_observations(tracker):
    initial = track_movie([0] * 7)
    obj = tracker(initial, batch_size=3)
    obj.PACP.batch_scroll(1)

    delete_observations(obj, [(0, 2), (0, 4)], planes=(1,))

    assert pending(obj.label_correspondance_T) == {}
    expected = initial.copy()
    expected[[2, 4], 1] = 0
    assert_effective_rasters(obj, expected)
    close_and_reopen(obj, expected, ([], []))


def test_spatial_fragment_and_leading_fragment_share_the_label_budget(tracker):
    initial = track_movie([0] * 7)
    initial[:, 3] = initial[:, 2]
    obj = tracker(initial, batch_size=3)
    obj.PACP.batch_scroll(1)

    press(obj.PACP, "d")
    for plane in (1, 2, 3):
        pick(obj, 0, 2, plane)
    pick(obj, 0, 3, 2)
    press(obj.PACP, "enter")

    assert pending(obj.label_correspondance_T) == {5: [[0, 2]], 6: [[0, 2]]}
    expected = track_movie([0, 0, None, 2, 2, 2, 2])
    expected[:, 3] = expected[:, 2]
    expected[3, 2] = 0
    expected[3, 3] = np.where(initial[3, 3], 2, 0)
    assert_effective_rasters(obj, expected)
    close_and_reopen(obj, expected, ([], []))


def test_one_gui_action_can_fragment_two_cells_at_different_edges(tracker):
    obj = tracker(movie([{0: 0, 1: 1}] * 7), batch_size=3)
    obj.PACP.batch_scroll(1)

    delete_observations(obj, [(1, 4), (0, 2)])

    assert pending(obj.label_correspondance_T) == {t: [[0, 2], [1, 3]] for t in (5, 6)}
    expected = movie([{0: 0, 1: 1}] * 2 + [{1: 1}, {0: 2, 1: 1}, {0: 2}] + [{0: 2, 1: 3}] * 2)
    assert_effective_rasters(obj, expected)
    close_and_reopen(obj, expected, ([], []))


def test_leading_fragment_updates_a_filtered_selection(tracker):
    obj = tracker(movie([{0: 0, 1: 1}] * 7), batch_size=3)
    obj.PACP.batch_scroll(1)
    obj.jitcells_selected = List([obj._get_cell(0)])
    obj.update_label_attributes()
    obj.PACP.reinit(obj)
    assert list(obj._labels_selected) == [0]

    delete_observations(obj, [(0, 2)])

    assert list(obj._labels) == [2, 1]
    assert list(obj._labels_selected) == [2]
    assert [(cell.label, list(cell.times)) for cell in obj.jitcells_selected] == [(2, [1, 2])]
    expected = movie([{0: 0, 1: 1}] * 2 + [{1: 1}] + [{0: 2, 1: 1}] * 4)
    assert_effective_rasters(obj, expected)
    close_and_reopen(obj, expected, ([], []))


def test_boundaries_move_annotations_by_time_and_blocking_to_the_tail(tracker):
    obj = tracker(movie([{0: 0}] * 6 + [{1: 1, 2: 2}] * 3), batch_size=3, start_source=100)
    mark_apoptosis(obj, 0, 1)
    obj.PACP.batch_scroll(1)
    mark_apoptosis(obj, 0, 3)
    mark_apoptosis(obj, 0, 4)
    obj.PACP.batch_scroll(1)
    mark_apoptosis(obj, 0, 5)
    mark_mitosis(obj, [(0, 5), (1, 6), (2, 6)])
    obj.PACP.batch_scroll(-1)

    press(obj.PACP, "d")
    for time in (2, 4):
        for plane in (1, 2):
            pick(obj, 0, time, plane)
    # The GUI picker filters blocked cells, so block after picking the observations.
    obj.block_cells([[0, 2, 2]])
    press(obj.PACP, "enter")

    assert annotations(obj) == ([[0, 1], [3, 3], [4, 5]], [[[4, 5], [1, 6], [2, 6]]])
    assert list(obj.blocked_cells) == [4]
    assert_effective_rasters(obj, movie([{0: 0}] * 2 + [{}, {0: 3}, {}, {0: 4}] + [{1: 1, 2: 2}] * 3))
    expected = movie([{0: 0}] * 2 + [{}, {0: 1}, {}, {0: 2}] + [{1: 3, 2: 4}] * 3)
    reopened = close_and_reopen(obj, expected, ([[0, 1], [1, 3], [2, 5]], [[[2, 5], [3, 6], [4, 6]]]))
    assert list(reopened.blocked_cells) == [2]
    names = {f"{index}.npy" for index in range(100, 109)}
    assert {file.name for file in Path(obj.path_to_save).glob("*.npy")} == names
    assert {file.name for file in Path(obj.path_to_backup).glob("*.npy")} == names


def test_batch_and_full_movie_deletion_preserve_global_identities(tracker, tmp_path):
    early = {0: 0, 1: 1, 2: 2}
    late = {1: 1, 2: 2, 3: 3, 4: 4}
    initial = movie([early] * 6 + [late] * 2)
    expected = movie([{2: 2}] * 4 + [early] * 2 + [late] * 2)
    for batch_size, labels in ((4, (6, 5, 2, 3, 4)), (8, (0, 1, 2, 3, 4))):
        obj = tracker(initial, directory=tmp_path / str(batch_size), batch_size=batch_size)
        if batch_size == 4:
            obj.PACP.batch_scroll(1)
        mark_mitosis(obj, [(0, 5), (3, 6), (4, 6)])
        mark_apoptosis(obj, 1, 6)
        press(obj.PACP, "b")
        select(obj, 2, 6)
        press(obj.PACP, "enter")
        if batch_size == 4:
            obj.PACP.batch_scroll(-1)

        # Delete exactly the same observations. In the small batch both tracks retire.
        delete_observations(obj, [(geometry, t) for geometry in (1, 0) for t in range(4)])

        # One map reconciles all frames and the annotation and blocking identities.
        label_map = dict(zip(labels, range(5)))
        raster = np.zeros_like(expected)
        for label, identity in label_map.items():
            raster[expected == identity + 1] = label + 1
        assert_effective_rasters(obj, raster)
        apoptosis, mitoses = annotations(obj)
        assert [[label_map[label], t] for label, t in apoptosis] == [[1, 6]]
        assert [[[label_map[label], t] for label, t in event] for event in mitoses] == [
            [[0, 5], [3, 6], [4, 6]],
        ]
        assert [label_map[label] for label in obj.blocked_cells] == [2]


def test_trailing_fragment_follows_a_queued_incoming_label(merged_head_with_incoming_continuation):
    obj, _ = merged_head_with_incoming_continuation

    delete_observations(obj, [(1, 3)])

    assert pending(obj.label_correspondance_T) == {t: [[0, 2], [1, 3]] for t in range(4, 8)}
    assert annotations(obj) == ([[3, 5]], [])
    assert_effective_rasters(obj, movie([{0: 0}] * 2 + [{0: 2, 1: 0}, {0: 2}] + [{0: 2, 1: 3}] * 4))
    expected = movie([{0: 0}] * 2 + [{0: 1, 1: 0}, {0: 1}] + [{0: 1, 1: 2}] * 4)
    close_and_reopen(obj, expected, ([[2, 5]], []))


def test_trailing_fragment_uses_the_deferred_logical_label(tracker):
    obj = tracker(track_movie([0] * 7), batch_size=4)
    split_in_time(obj, 0, 1, 2)
    press(obj.PACP, "u")
    assert pending(obj.label_correspondance_T_subs) == {t: [[0, 1]] for t in range(4, 7)}

    delete_observations(obj, [(0, 3)])

    assert pending(obj.label_correspondance_T) == {t: [[1, 2]] for t in range(4, 7)}
    expected = track_movie([0, 0, 1, None, 2, 2, 2])
    assert_effective_rasters(obj, expected)
    for delta in (1, -1, 1):
        obj.PACP.batch_scroll(delta)
        assert_effective_rasters(obj, expected)
    close_and_reopen(obj, expected, ([], []))


def test_leading_fragment_uses_the_logical_label_in_a_skipped_batch(tracker):
    obj = tracker(track_movie([0] * 11), batch_size=3)
    split_in_time(obj, 0, 1, 2)
    obj.PACP.batch_scroll(3)
    assert obj.batch_times_list_global == [6, 7, 8]
    assert obj.label_correspondance_T_subs[5].tolist() == [[0, 1]]

    delete_observations(obj, [(0, 6)])

    assert pending(obj.label_correspondance_T) == {9: [[1, 2]], 10: [[1, 2]]}
    expected = track_movie([0, 0, 1, 1, 1, 1, None, 2, 2, 2, 2])
    assert_effective_rasters(obj, expected)
    for delta in (-1, 1):
        obj.PACP.batch_scroll(delta)
        assert_effective_rasters(obj, expected)
    close_and_reopen(obj, expected, ([], []))


def test_same_plane_join_fragments_both_donors_at_the_boundary(tracker):
    initial = movie([{0: 0, 1: 1}] * 7)
    initial[:, 1] = 0
    obj = tracker(initial, batch_size=3)
    obj.PACP.batch_scroll(1)

    press(obj.PACP, "j")
    pick(obj, 0, 4, 2)
    pick(obj, 1, 4, 2)
    press(obj.PACP, "enter")

    assert pending(obj.label_correspondance_T) == {t: [[0, 2], [1, 3]] for t in (5, 6)}
    expected = movie([{0: 0, 1: 1}] * 4 + [{0: 4, 1: 4}] + [{0: 2, 1: 3}] * 2)
    expected[:, 1] = 0
    assert_effective_rasters(obj, expected)
    expected = movie([{0: 0, 1: 1}] * 4 + [{0: 2, 1: 2}] + [{0: 3, 1: 4}] * 2)
    expected[:, 1] = 0
    close_and_reopen(obj, expected, ([], []))


def test_boundary_capacity_rejects_before_mutation_then_accepts_exact_fit(tracker):
    high = MAX_CELL_LABEL - 1
    initial = movie([{0: 0, 1: high}] * 7)
    initial[:, 3] = np.where(initial[:, 2] == 1, 1, 0)
    obj = tracker(initial, batch_size=3)
    mark_apoptosis(obj, 0, 1)
    mark_apoptosis(obj, 0, 2)
    press(obj.PACP, "d")
    pick(obj, 0, 1, 2)
    for plane in (1, 2, 3):
        pick(obj, 0, 2, plane)
    picker = obj.PACP.CP

    def bookkeeping():
        return (
            cell_state(obj), list(obj._labels), list(obj._labels_selected),
            [cell.label for cell in obj.jitcells_selected], annotations(obj),
            list(obj.blocked_cells), [list(row) for row in obj.unique_labels_T],
            obj.max_label, list(obj.max_label_T), obj.max_label_batch,
            pending(obj.label_correspondance_T), pending(obj.label_correspondance_T_subs),
            pending(obj.new_label_correspondance_T), obj.nactions, list(map(tuple, obj._tz_actions)),
            [list(item) for item in obj.PACP.list_of_cells],
            obj._masks_stack.tobytes(), obj._outlines_stack.tobytes(),
        )

    before = bookkeeping()
    with pytest.raises(OverflowError, match="Maximum cell label capacity exceeded"):
        press(obj.PACP, "enter")
    assert bookkeeping() == before
    assert obj.PACP.CP is picker and obj.PACP.current_state == "del"
    assert_rasters(obj, initial)
    press(obj.PACP, "escape")

    delete_observations(obj, [(0, 2)], planes=(1, 2, 3))

    assert pending(obj.label_correspondance_T) == {t: [[0, MAX_CELL_LABEL]] for t in range(3, 7)}
    assert annotations(obj) == ([[0, 1]], [])
    expected = movie([{0: 0, 1: high}] * 2 + [{1: high}] + [{0: MAX_CELL_LABEL, 1: high}] * 4)
    expected[:, 3] = np.where(initial[:, 3] != 0, expected[:, 2], 0)
    assert_effective_rasters(obj, expected)
    finalized = movie([{0: 0, 1: 1}] * 2 + [{1: 1}] + [{0: 2, 1: 1}] * 4)
    finalized[:, 3] = np.where(expected[:, 3] != 0, finalized[:, 2], 0)
    close_and_reopen(obj, finalized, ([[0, 1]], []))


@pytest.mark.parametrize("save_between", [False, True], ids=["one-save", "intermediate-saves"])
def test_delete_merge_split_preserves_injective_future_identities(tracker, save_between):
    initial = movie([{0: 0}] * 2 + [{0: 0, 1: 1}] * 6)
    obj = tracker(initial, batch_size=4)
    assert obj.batch_times_list_global == [0, 1, 2, 3]
    future = range(4, 8)

    delete_observations(obj, [(0, 2), (0, 3)])

    assert pending(obj.label_correspondance_T) == {t: [[0, 2]] for t in future}
    finalized = movie([{0: 0}] * 2 + [{1: 1}] * 2 + [{0: 2, 1: 1}] * 4)
    assert_effective_rasters(obj, finalized)
    if save_between:
        press(obj.PACP, "u")
        assert pending(obj.label_correspondance_T_subs) == {t: [[0, 2]] for t in future}
        assert_effective_rasters(obj, finalized)

    obj._z_slider.set_val(2)
    press(obj.PACP, "C")
    select(obj, 0, 1)
    select(obj, 1, 2)
    press(obj.PACP, "enter")

    merge_rows = [[1, 0]] if save_between else [[0, 2], [1, 0]]
    assert pending(obj.label_correspondance_T) == {t: merge_rows for t in future}
    assert_effective_rasters(obj, movie([{0: 0}] * 2 + [{1: 0}] * 2 + [{0: 2, 1: 0}] * 4))
    if save_between:
        press(obj.PACP, "u")
        assert pending(obj.label_correspondance_T_subs) == {t: [[0, 1], [1, 0]] for t in future}
        assert_effective_rasters(obj, movie([{0: 0}] * 2 + [{1: 0}] * 2 + [{0: 1, 1: 0}] * 4))

    press(obj.PACP, "S")
    select(obj, 0, 1)
    select(obj, 1, 2)
    press(obj.PACP, "enter")

    split_rows = [[0, 2]] if save_between else [[0, 2], [1, 3]]
    assert pending(obj.label_correspondance_T) == {t: split_rows for t in future}
    a, b = (1, 2) if save_between else (2, 3)
    assert_effective_rasters(obj, movie([{0: 0}] * 2 + [{1: b}] * 2 + [{0: a, 1: b}] * 4))
    if save_between:
        press(obj.PACP, "u")
        assert_effective_rasters(obj, finalized)
    close_and_reopen(obj, finalized, ([], []))
