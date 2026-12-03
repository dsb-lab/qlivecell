import numpy as np

from test_cell_discontinuities import press
from test_empty_batch_propagation import (
    assert_rasters,
    close_and_reopen,
    mark_apoptosis,
    movie,
    pending,
)
from test_join_cells import tracker
from test_spatial_merge import pick
from test_temporal_merge import annotations, select
from test_whole_cell_deletion import delete_whole_cell


def split_in_time(obj, label, head, tail):
    obj._z_slider.set_val(2)
    press(obj.PACP, "S")
    select(obj, label, head)
    select(obj, label, tail)
    press(obj.PACP, "enter")


def mark_mitosis(obj, members):
    obj._z_slider.set_val(2)
    press(obj.PACP, "M")
    for label, time in members:
        select(obj, label, time)
    press(obj.PACP, "enter")


def test_future_split_annotation_follows_cell_when_compacted_label_is_occupied(tracker):
    initial = movie([{0: 0}] * 4 + [{0: 0, 1: 1}] * 3)
    obj = tracker(initial, batch_size=3)
    mark_apoptosis(obj, 0, 1)
    obj.PACP.batch_scroll(2)
    mark_apoptosis(obj, 0, 5)
    mark_apoptosis(obj, 1, 6)
    obj.PACP.batch_scroll(-1)
    mark_apoptosis(obj, 0, 3)
    assert obj.batch_times_list_global == [2, 3, 4]
    assert annotations(obj) == ([[0, 1], [0, 5], [1, 6], [0, 3]], [])

    split_in_time(obj, 0, 2, 3)

    assert annotations(obj) == ([[0, 1], [2, 5], [1, 6], [2, 3]], [])
    assert [list(labels) for labels in obj.unique_labels_T] == [
        [0], [0], [0], [2], [1, 2], [0, 1], [0, 1],
    ]
    assert pending(obj.label_correspondance_T) == {5: [[0, 2]], 6: [[0, 2]]}
    assert_rasters(obj, initial)
    expected_events = ([[0, 1], [1, 5], [2, 6], [1, 3]], [])
    edited = movie([{0: 0}] * 3 + [{0: 1}, {0: 1, 1: 2}] + [{0: 0, 1: 1}] * 2)
    expected = movie([{0: 0}] * 3 + [{0: 1}] + [{0: 1, 1: 2}] * 3)

    for _ in range(2):
        press(obj.PACP, "u")
        assert_rasters(obj, edited)
        assert pending(obj.label_correspondance_T_subs) == {
            5: [[0, 1], [1, 2]], 6: [[0, 1], [1, 2]],
        }
        assert annotations(obj) == expected_events

    for delta in (1, -2, 2):
        obj.PACP.batch_scroll(delta)
        assert_rasters(obj, expected)
        assert annotations(obj) == expected_events
    close_and_reopen(obj, expected, expected_events)


def test_empty_batch_annotation_follows_continuation_compacted_back_to_zero(tracker):
    initial = movie([{}] * 2 + [{0: 0}] * 5)
    obj = tracker(initial, batch_size=3)
    obj.PACP.batch_scroll(2)
    mark_apoptosis(obj, 0, 6)
    obj.PACP.batch_scroll(-1)
    mark_apoptosis(obj, 0, 3)
    assert obj.batch_times_list_global == [2, 3, 4]
    assert annotations(obj) == ([[0, 6], [0, 3]], [])

    delete_whole_cell(obj, 0, 3)

    assert not obj.jitcells
    assert_rasters(obj, initial)
    assert annotations(obj) == ([[1, 6]], [])
    assert pending(obj.label_correspondance_T) == {5: [[0, 1]], 6: [[0, 1]]}
    close_and_reopen(obj, movie([{}] * 5 + [{0: 0}] * 2), ([[0, 6]], []))


def test_split_annotation_returns_to_the_stored_label_after_another_cell_is_deleted(tracker):
    initial = movie([{0: 0}] * 2 + [{1: 1}] * 5)
    obj = tracker(initial, batch_size=5)
    obj.PACP.batch_scroll(1)
    mark_apoptosis(obj, 1, 6)
    obj.PACP.batch_scroll(-1)
    mark_apoptosis(obj, 1, 4)

    split_in_time(obj, 1, 2, 4)
    assert annotations(obj) == ([[2, 6], [2, 4]], [])
    delete_whole_cell(obj, 0, 1)

    assert annotations(obj) == ([[2, 6], [2, 4]], [])
    assert pending(obj.label_correspondance_T) == {5: [[1, 2]], 6: [[1, 2]]}
    expected = movie([{}] * 2 + [{1: 0}] * 2 + [{1: 1}] * 3)
    close_and_reopen(obj, expected, ([[1, 6], [1, 4]], []))


def test_spatial_merge_compacts_retired_donors_future_annotations(tracker):
    initial = movie([{0: 0}] * 3 + [{0: 0, 1: 1}, {0: 0, 2: 2}] + [{1: 1, 2: 2}] * 2)
    initial[3, 1][initial[3, 1] == 2] = 0
    initial[3, 2][initial[3, 2] == 1] = 0
    obj = tracker(initial, batch_size=3)
    obj.PACP.batch_scroll(2)
    mark_mitosis(obj, ((0, 4), (1, 5), (2, 5)))
    mark_apoptosis(obj, 1, 6)
    mark_apoptosis(obj, 2, 6)
    obj.PACP.batch_scroll(-1)
    mark_apoptosis(obj, 1, 3)
    assert annotations(obj) == ([[1, 6], [2, 6], [1, 3]], [[[0, 4], [1, 5], [2, 5]]])

    press(obj.PACP, "c")
    pick(obj, 0, 3, 1)
    pick(obj, 1, 3, 2)
    press(obj.PACP, "enter")

    assert annotations(obj) == ([[3, 6], [2, 6]], [[[0, 4], [3, 5], [2, 5]]])
    assert pending(obj.label_correspondance_T) == {5: [[1, 3]], 6: [[1, 3]]}
    expected = movie([{0: 0}] * 4 + [{0: 0, 2: 1}] + [{1: 2, 2: 1}] * 2)
    expected[3, 2] = initial[3, 2] == 2  # The receiver takes the donor's plane.
    close_and_reopen(obj, expected, ([[2, 6], [1, 6]], [[[0, 4], [2, 5], [1, 5]]]))


def test_temporal_merge_keeps_transferred_and_unrelated_annotations(tracker):
    initial = movie([{0: 0}] * 4 + [{1: 1}] + [{1: 1, 2: 2}] * 2)
    obj = tracker(initial, batch_size=3)
    obj.PACP.batch_scroll(2)
    mark_apoptosis(obj, 1, 6)
    mark_apoptosis(obj, 2, 6)
    obj.PACP.batch_scroll(-1)
    mark_apoptosis(obj, 1, 4)

    press(obj.PACP, "C")
    select(obj, 0, 3)
    select(obj, 1, 4)
    press(obj.PACP, "enter")

    assert annotations(obj) == ([[0, 6], [2, 6], [0, 4]], [])
    assert pending(obj.label_correspondance_T) == {5: [[1, 0]], 6: [[1, 0]]}
    expected = movie([{0: 0}] * 4 + [{1: 0}] + [{1: 0, 2: 1}] * 2)
    close_and_reopen(obj, expected, ([[0, 6], [1, 6], [0, 4]], []))


def test_same_plane_join_compacts_tail_annotations(tracker):
    initial = movie([{0: 0, 1: 1}] * 7)
    initial[:, 1][initial[:, 1] == 2] = 0
    obj = tracker(initial, batch_size=3)
    obj.PACP.batch_scroll(2)
    mark_apoptosis(obj, 1, 6)
    obj.PACP.batch_scroll(-1)
    mark_apoptosis(obj, 1, 4)
    mark_apoptosis(obj, 0, 3)
    mark_apoptosis(obj, 1, 3)

    press(obj.PACP, "j")
    select(obj, 0, 3)
    select(obj, 1, 3)
    press(obj.PACP, "enter")

    assert annotations(obj) == ([[2, 6], [2, 4], [0, 3]], [])
    assert pending(obj.label_correspondance_T) == {5: [[1, 2]], 6: [[1, 2]]}
    expected = movie([{0: 0, 1: 1}] * 4 + [{0: 0, 1: 3}] * 3)
    expected[:4, 1][expected[:4, 1] == 2] = 0
    expected[4:, 1][expected[4:, 1] == 4] = 0
    expected[3, 2] = np.where(initial[3, 2] > 0, 3, 0)
    close_and_reopen(obj, expected, ([[3, 6], [3, 4], [0, 3]], []))


def test_simultaneous_compaction_swap_preserves_mitosis_roles(tracker):
    initial = movie([{0: 0}, {1: 1}, {0: 0, 2: 2}, {0: 0, 1: 1, 2: 2}])
    initial[0, 1] = 0
    obj = tracker(initial)
    mark_mitosis(obj, ((1, 1), (0, 2), (2, 2)))
    mark_apoptosis(obj, 0, 3)
    mark_apoptosis(obj, 1, 3)

    press(obj.PACP, "d")
    select(obj, 0, 0)
    press(obj.PACP, "enter")

    assert annotations(obj) == ([[0, 3], [1, 3]], [[[1, 1], [0, 2], [2, 2]]])
    assert pending(obj.label_correspondance_T) == {}
    expected = movie([{}, {1: 0}, {0: 1, 2: 2}, {0: 1, 1: 0, 2: 2}])
    expected_events = ([[1, 3], [0, 3]], [[[0, 1], [1, 2], [2, 2]]])
    press(obj.PACP, "u")
    assert obj.new_label_correspondance_T[3].tolist() == [[0, 1], [1, 0]]
    for _ in range(2):
        assert_rasters(obj, expected)
        assert annotations(obj) == expected_events
        press(obj.PACP, "u")
    close_and_reopen(obj, expected, expected_events)
