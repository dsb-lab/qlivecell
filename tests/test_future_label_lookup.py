import numpy as np
import pytest

from qlivecell.celltrack.core.tools.batch_tools import _future_label_changes, add_lab_change
from qlivecell.celltrack.core.tools.ct_tools import compute_labels_stack
from test_cell_discontinuities import press
from test_empty_batch_propagation import (
    assert_rasters, close_and_reopen, mark_apoptosis, movie, pending,
)
from test_join_cells import tracker
from test_temporal_merge import annotations, select
from test_whole_cell_deletion import delete_whole_cell


@pytest.mark.parametrize("rows, label, expected", [
    pytest.param([], 0, [(1, None)], id="unchanged"),
    pytest.param([[1, 2]], 2, [(1, 0)], id="incoming"),
    pytest.param([[0, 2], [1, 0]], 0, [(1, 1)], id="incoming-and-outgoing"),
    pytest.param([[0, 2]], 0, [], id="outgoing-only"),
    pytest.param([[0, 1], [1, 0]], 0, [(1, 1)], id="swap-incoming-to-zero"),
    pytest.param([[0, 1], [1, 0]], 1, [(1, 0)], id="swap-incoming-to-one"),
])
def test_future_label_source(rows, label, expected):
    changes = [np.empty((0, 2), dtype=np.uint16),
               np.array(rows, dtype=np.uint16).reshape((-1, 2))]
    assert list(_future_label_changes(1, label, changes, [[0, 1], [0, 1]])) == expected


def test_successive_changes_can_cancel_both_pending_rows():
    changes = [np.array([[0, 2], [1, 0]], dtype=np.uint16)]
    for source, destination, expected in (
        (0, 3, [[0, 2], [1, 3]]),
        (3, 4, [[0, 2], [1, 4]]),
        (4, 1, [[0, 2]]),
        (2, 0, []),
    ):
        add_lab_change(0, [[source, destination]], changes, [[0, 1]])
        assert changes[0].tolist() == expected
    assert changes[0].shape == (0, 2)


def assert_logical_rasters(obj, stored, expected):
    assert_rasters(obj, stored)
    assert pending(obj.label_correspondance_T_subs) == {}
    first_future = obj.batch_times_list_global[-1] + 1
    live = compute_labels_stack(np.zeros_like(expected[:first_future]), obj.jitcells)
    np.testing.assert_array_equal(live, expected[:first_future])
    for time in range(first_future, len(stored)):
        logical = stored[time].copy()
        for source, dest in obj.label_correspondance_T[time]:
            logical[stored[time] == source + 1] = dest + 1
        np.testing.assert_array_equal(logical, expected[time], err_msg=f"global time {time}")


@pytest.fixture
def merged_head_with_incoming_continuation(tracker):
    initial = movie([{0: 0}] * 2 + [{0: 0, 1: 1}] * 6)
    obj = tracker(initial, batch_size=4)
    assert obj.batch_times_list_global == [0, 1, 2, 3]
    assert pending(obj.label_correspondance_T) == {}
    assert pending(obj.label_correspondance_T_subs) == {}
    assert_rasters(obj, initial)

    obj.PACP.batch_scroll(1)
    assert obj.batch_times_list_global == [3, 4, 5, 6]
    mark_apoptosis(obj, 1, 5)
    obj.PACP.batch_scroll(-1)
    assert obj.batch_times_list_global == [0, 1, 2, 3]

    press(obj.PACP, "S")
    select(obj, 0, 1)
    select(obj, 0, 2)
    press(obj.PACP, "enter")
    assert pending(obj.label_correspondance_T) == {t: [[0, 2]] for t in range(4, 8)}

    press(obj.PACP, "C")
    select(obj, 0, 1)
    select(obj, 1, 2)
    press(obj.PACP, "enter")
    assert pending(obj.label_correspondance_T) == {t: [[0, 2], [1, 0]] for t in range(4, 8)}
    assert annotations(obj) == ([[0, 5]], [])
    assert_logical_rasters(obj, initial, movie([{0: 0}] * 2 + [{0: 2, 1: 0}] * 6))
    return obj, initial


def test_gui_split_follows_incoming_continuation(merged_head_with_incoming_continuation):
    obj, initial = merged_head_with_incoming_continuation
    press(obj.PACP, "S")
    select(obj, 0, 1)
    select(obj, 1, 2)  # Pick B's geometry, which now carries logical label 0.
    press(obj.PACP, "enter")

    assert pending(obj.label_correspondance_T) == {t: [[0, 2], [1, 3]] for t in range(4, 8)}
    assert annotations(obj) == ([[3, 5]], [])
    assert_logical_rasters(obj, initial, movie([{0: 0}] * 2 + [{0: 2, 1: 3}] * 6))
    close_and_reopen(obj, movie([{0: 0}] * 2 + [{0: 1, 1: 2}] * 6), ([[2, 5]], []))


def test_gui_retirement_follows_incoming_continuation(merged_head_with_incoming_continuation):
    obj, initial = merged_head_with_incoming_continuation
    delete_whole_cell(obj, 0, 1)

    assert pending(obj.label_correspondance_T) == {t: [[0, 2], [1, 3]] for t in range(4, 8)}
    assert annotations(obj) == ([[3, 5]], [])
    assert_logical_rasters(obj, initial, movie([{}] * 2 + [{0: 2}] * 2 + [{0: 2, 1: 3}] * 4))
    close_and_reopen(obj, movie([{}] * 2 + [{0: 0}] * 2 + [{0: 0, 1: 1}] * 4), ([[1, 5]], []))


def test_capacity_preflight_reserves_incoming_continuation(merged_head_with_incoming_continuation):
    obj, _ = merged_head_with_incoming_continuation
    max_label = obj._manual_max_label()
    assert max_label == 2
    assert obj._max_label_after_removals([0], max_label) == 3
