from matplotlib.backend_bases import NavigationToolbar2
import numpy as np
from numba import types
from numba.typed import List
import pytest

from qlivecell.celltrack.core.dataclasses import MAX_CELL_LABEL
from qlivecell.celltrack.core.tools.batch_tools import (
    remove_static_labels_label_correspondance,
    update_new_label_correspondance,
    update_unique_labels_T,
)
from test_annotation_compaction import mark_mitosis, split_in_time
from test_boundary_fragmentation import assert_effective_rasters, delete_observations
from test_cell_discontinuities import press
from test_empty_batch_propagation import (
    assert_rasters, close_and_reopen, mark_apoptosis, movie, pending,
)
from test_join_cells import tracker
from test_spatial_merge import pick
from test_spatial_merge_fragments import merge_in_z, spatial_movie
from test_temporal_merge import annotations


def label_rows(rows):
    return np.array(rows, dtype=np.uint16).reshape((-1, 2))


@pytest.mark.parametrize("manual, original, expected", [
    pytest.param([[4, 6]], [8, 4], [8, 6], id="substitution"),
    pytest.param([[0, 2], [1, 0]], [1, 7, 0], [0, 7, 2], id="chain"),
    pytest.param([[0, 1], [1, 0]], [0, 1, 7], [1, 0, 7], id="swap"),
    pytest.param([[0, 1], [1, 2], [2, 0]], [0, 1, 2, 7], [1, 2, 0, 7], id="cycle"),
])
@pytest.mark.parametrize("reverse", [False, True], ids=["manual-forward", "manual-reversed"])
def test_presence_projects_original_labels_in_place(manual, original, expected, reverse):
    rows = label_rows(manual[::-1] if reverse else manual)
    changes = List([label_rows([[8, 9]]), rows, label_rows([[9, 8]])])
    labels = List(np.array(original, dtype=np.uint16))
    before = List([np.uint16(8)])
    after = List([np.uint16(9)])
    presence = List([before, labels, after])

    update_unique_labels_T(1, 2, changes, presence)

    assert list(labels) == expected
    assert [list(frame) for frame in presence] == [[8], expected, [9]]
    assert rows.tolist() == (manual[::-1] if reverse else manual)


@pytest.mark.parametrize("manual, compaction, expected, nonstatic", [
    pytest.param([[4, 6]], [[6, 2], [8, 3]], [[4, 2], [8, 3]],
                 [[4, 2], [8, 3]], id="substitution-with-implicit-identity"),
    pytest.param([[0, 2], [1, 0]], [[2, 1], [0, 0]], [[0, 1], [1, 0]],
                 [[0, 1], [1, 0]], id="chain"),
    pytest.param([[0, 1], [1, 0]], [[1, 1], [0, 0]], [[0, 1], [1, 0]],
                 [[0, 1], [1, 0]], id="swap"),
    pytest.param([[0, 1], [1, 0]], [[0, 0], [1, 1]], [[1, 0], [0, 1]],
                 [[1, 0], [0, 1]], id="swap-reversed-compaction"),
    pytest.param([[0, 1], [1, 2], [2, 0]], [[1, 1], [2, 2], [0, 0]],
                 [[0, 1], [1, 2], [2, 0]], [[0, 1], [1, 2], [2, 0]], id="cycle"),
    pytest.param([[0, 6]], [[6, 0], [2, 1], [3, 3]], [[0, 0], [2, 1], [3, 3]],
                 [[2, 1]], id="partial-cancellation"),
    pytest.param([[0, MAX_CELL_LABEL], [MAX_CELL_LABEL, 0]],
                 [[MAX_CELL_LABEL, 0], [0, MAX_CELL_LABEL], [3, 3]],
                 [[0, 0], [MAX_CELL_LABEL, MAX_CELL_LABEL], [3, 3]], [],
                 id="complete-cancellation-at-highest-label"),
])
@pytest.mark.parametrize("reverse", [False, True], ids=["manual-forward", "manual-reversed"])
def test_compaction_uses_original_logical_sources(manual, compaction, expected, nonstatic, reverse):
    manual_order = manual[::-1] if reverse else manual
    rows = label_rows(manual_order)
    changes = List([label_rows([[1, 8]]), rows, label_rows([[2, 9]])])
    aliases = [label_rows(row) for row in ([[8, 7]], compaction, [[9, 7]])]
    compacted = List(aliases)

    update_new_label_correspondance(1, 2, changes, compacted)

    assert rows.tolist() == manual_order
    assert [row.tolist() for row in aliases] == [[[8, 7]], expected, [[9, 7]]]
    assert compacted[1].tolist() == expected
    remove_static_labels_label_correspondance(1, 2, compacted)
    np.testing.assert_array_equal(compacted[1], label_rows(nonstatic))


def test_empty_manual_tables_preserve_presence_and_compaction():
    changes = List([label_rows([]), label_rows([])])
    presence = List([List([np.uint16(5)]), List.empty_list(types.uint16)])
    compaction = List([label_rows([[5, 0]]), label_rows([])])

    update_unique_labels_T(0, 2, changes, presence)
    update_new_label_correspondance(0, 2, changes, compaction)

    assert [list(frame) for frame in presence] == [[5], []]
    assert compaction[0].tolist() == [[5, 0]]
    assert compaction[1].shape == (0, 2)


def merge_in_time(obj, head, tail):
    press(obj.PACP, "C")
    pick(obj, *head)
    pick(obj, *tail)
    press(obj.PACP, "enter")


def split_at_frame_two(obj, geometry, plane):
    press(obj.PACP, "S")
    pick(obj, geometry, 1, plane)
    pick(obj, geometry, 2, plane)
    press(obj.PACP, "enter")


@pytest.mark.parametrize("boundary", [False, True], ids=["split", "trailing-deletion"])
def test_merge_saves_pending_chain_and_future_apoptosis(tracker, boundary):
    initial = movie([{0: 0}] * 2 + [{0: 0, 1: 1}] * 6)
    obj = tracker(initial, batch_size=4)
    obj.PACP.batch_scroll(1)
    mark_apoptosis(obj, 1, 5)
    obj.PACP.batch_scroll(-1)
    assert obj.batch_times_list_global == [0, 1, 2, 3]

    if boundary:
        delete_observations(obj, [(0, 2), (0, 3)])
    else:
        split_in_time(obj, 0, 1, 2)
    assert pending(obj.label_correspondance_T) == {t: [[0, 2]] for t in range(4, 8)}
    merge_in_time(obj, (0, 1, 2), (1, 2, 2))

    assert pending(obj.label_correspondance_T) == {t: [[0, 2], [1, 0]] for t in range(4, 8)}
    live = {1: 0} if boundary else {0: 2, 1: 0}
    assert_effective_rasters(obj, movie([{0: 0}] * 2 + [live] * 2 + [{0: 2, 1: 0}] * 4))
    events = ([[0, 5]], [])
    assert annotations(obj) == events

    live = {1: 0} if boundary else {0: 1, 1: 0}
    expected = movie([{0: 0}] * 2 + [live] * 2 + [{0: 1, 1: 0}] * 4)
    saved = initial.copy()
    saved[:4] = expected[:4]
    for _ in range(2):
        press(obj.PACP, "u")
        assert_rasters(obj, saved)
        assert pending(obj.label_correspondance_T) == {}
        assert pending(obj.label_correspondance_T_subs) == {t: [[0, 1], [1, 0]] for t in range(4, 8)}
        assert annotations(obj) == events
    for delta, first in ((1, 3), (-1, 0), (1, 3)):
        obj.PACP.batch_scroll(delta)
        assert obj.batch_times_list_global == list(range(first, first + 4))
        assert_effective_rasters(obj, expected)
        assert annotations(obj) == events
    close_and_reopen(obj, expected, events)


def test_spatial_merge_saves_pending_donor_chain(tracker):
    planes = ((1,), (2,), (2,))
    head = [{0: 0, 1: 1}] * 2
    initial = spatial_movie(head + [{0: 0, 1: 1, 2: 2}] * 6, planes)
    obj = tracker(initial, batch_size=4)
    split_in_time(obj, 1, 1, 2)
    merge_in_time(obj, (1, 1, 2), (2, 2, 2))
    assert pending(obj.label_correspondance_T) == {t: [[1, 3], [2, 1]] for t in range(4, 8)}

    merge_in_z(obj, 3, ((0, 1), (1, 2)))

    assert pending(obj.label_correspondance_T) == {t: [[1, 4], [2, 1]] for t in range(4, 8)}
    merged = {0: 0, 1: 0, 2: 1}
    logical = head + [{0: 0, 1: 3, 2: 1}, merged] + [{0: 0, 1: 4, 2: 1}] * 4
    assert_effective_rasters(obj, spatial_movie(logical, planes))
    press(obj.PACP, "u")
    assert pending(obj.label_correspondance_T_subs) == {t: [[1, 3], [2, 1]] for t in range(4, 8)}
    saved = head + [{0: 0, 1: 2, 2: 1}, merged] + [{0: 0, 1: 3, 2: 1}] * 4
    close_and_reopen(obj, spatial_movie(saved, planes), ([], []))


@pytest.mark.parametrize("destinations", [(1, 0), (1, 2, 0)], ids=["swap", "cycle"])
def test_gui_permutation_saves_in_encounter_order(tracker, destinations):
    original = {geometry: geometry for geometry in range(len(destinations))}
    planes = ((2,),) * len(destinations)
    initial = spatial_movie([original] * 8, planes)
    obj = tracker(initial, batch_size=4)
    obj.PACP.batch_scroll(1)
    mark_apoptosis(obj, 0, 5)
    obj.PACP.batch_scroll(-1)
    for geometry in original:
        split_at_frame_two(obj, geometry, 2)
    for geometry, destination in enumerate(destinations):
        merge_in_time(obj, (destination, 1, 2), (geometry, 2, 2))

    rows = [[source, destination] for source, destination in enumerate(destinations)]
    assert pending(obj.label_correspondance_T) == {t: rows for t in range(4, 8)}
    expected = spatial_movie([original] * 2 + [dict(enumerate(destinations))] * 6, planes)
    assert_effective_rasters(obj, expected)

    press(obj.PACP, "u")
    assert pending(obj.label_correspondance_T) == {}
    assert pending(obj.label_correspondance_T_subs) == {t: rows for t in range(4, 8)}
    assert list(obj.unique_labels_T[4]) == list(destinations)
    assert_effective_rasters(obj, expected)
    assert annotations(obj) == ([[destinations[0], 5]], [])

    # Split each rotated track at the same boundary and put its original tail back.
    for geometry, destination in enumerate(destinations):
        press(obj.PACP, "S")
        pick(obj, destination, 1, 2)
        pick(obj, geometry, 2, 2)
        press(obj.PACP, "enter")
    for geometry in original:
        merge_in_time(obj, (geometry, 1, 2), (geometry, 2, 2))

    inverse = [[destination, source] for source, destination in rows]
    assert pending(obj.label_correspondance_T) == {t: inverse for t in range(4, 8)}
    assert_effective_rasters(obj, initial)
    events = ([[0, 5]], [])
    assert annotations(obj) == events
    press(obj.PACP, "u")
    assert_effective_rasters(obj, initial)
    close_and_reopen(obj, initial, events)


def test_merge_saves_future_mitosis_roles(tracker):
    initial = movie([{0: 0}] * 2 + [{0: 0, 1: 1}] * 4 + [{0: 0, 2: 2, 3: 3}] * 2)
    obj = tracker(initial, batch_size=4)
    obj.PACP.batch_scroll(1)
    mark_mitosis(obj, ((1, 5), (2, 6), (3, 6)))
    obj.PACP.batch_scroll(-1)
    split_in_time(obj, 0, 1, 2)
    merge_in_time(obj, (0, 1, 2), (1, 2, 2))

    events = ([], [[[0, 5], [2, 6], [3, 6]]])
    assert annotations(obj) == events
    assert pending(obj.label_correspondance_T) == {
        4: [[0, 4], [1, 0]], 5: [[0, 4], [1, 0]], 6: [[0, 4]], 7: [[0, 4]],
    }
    expected = movie([{0: 0}] * 2 + [{0: 1, 1: 0}] * 4 + [{0: 1, 2: 2, 3: 3}] * 2)
    close_and_reopen(obj, expected, events)


def test_first_appearance_encounter_order_selects_spatial_merge_receiver(tracker):
    obj = tracker(spatial_movie([{0: 0, 1: 2, 2: 1}] * 8), batch_size=4)
    obj.PACP.batch_scroll(1)
    mark_apoptosis(obj, 1, 4)
    mark_apoptosis(obj, 1, 5)
    obj.PACP.batch_scroll(-1)

    split_at_frame_two(obj, 0, 1)
    split_at_frame_two(obj, 1, 2)
    merge_in_time(obj, (1, 1, 2), (0, 2, 1))
    for geometry, time, plane in ((1, 2, 2), (2, 1, 3)):
        press(obj.PACP, "D")
        pick(obj, geometry, time, plane)
        press(obj.PACP, "enter")
    assert pending(obj.label_correspondance_T) == {t: [[0, 2], [2, 5], [1, 6]] for t in range(4, 8)}
    assert annotations(obj) == ([[5, 4], [5, 5]], [])

    press(obj.PACP, "u")
    encounter_order = list(obj.unique_labels_T[4])
    deferred = pending(obj.label_correspondance_T_subs)
    head = [{0: 0, 1: 1}] * 2 + [{0: 1}] * 2
    same_birth = {0: 1, 1: 3, 2: 2}
    obj = close_and_reopen(obj, spatial_movie(head + [same_birth] * 4), ([[3, 4], [3, 5]], []))
    assert encounter_order == [1, 2, 3]
    assert deferred == {t: [[0, 1], [1, 2], [2, 3]] for t in range(4, 8)}

    obj.plot(update_labels=False, block_plot=False)
    NavigationToolbar2(obj.PACP.fig.canvas)
    press(obj.PACP, "enter")
    obj.PACP.batch_scroll(1)
    merge_in_z(obj, 5, ((1, 2), (2, 3)))

    # C retains label 2 and takes B's plane at frame 5. B's event at frame 4 survives.
    events = ([[3, 4]], [])
    assert annotations(obj) == events
    expected = spatial_movie(head + [same_birth, {0: 1, 1: 2, 2: 2}] + [{0: 1, 1: 4, 2: 2}] * 2)
    assert_effective_rasters(obj, expected)
    close_and_reopen(obj, expected, events)
