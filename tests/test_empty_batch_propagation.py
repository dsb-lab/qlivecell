from pathlib import Path

from matplotlib.backend_bases import CloseEvent
import numpy as np
import pytest

from qlivecell import cellSegTrack
from test_cell_discontinuities import press
from test_join_cells import paint, rectangle, tracker
from test_temporal_merge import POINTS, annotations, select
from test_whole_cell_deletion import delete_whole_cell


def movie(frames):
    """Render explicit geometry-to-label assignments as native ZYX rasters."""
    rasters = np.zeros((len(frames), 5, 16, 16), dtype=np.uint16)
    for t, frame in enumerate(frames):
        for geometry, label in frame.items():
            x, y = POINTS[geometry]
            paint(rasters[t], label, 1, rectangle(x - 1, y - 1, 3 + t % 2, 2))
            paint(rasters[t], label, 2, rectangle(x - 1, y - 1, 3, 3 + geometry))
    return rasters


def assert_rasters(obj, expected):
    for t, raster in enumerate(expected):
        actual = np.load(Path(obj.path_to_save) / f"{obj.source_indices[t]}.npy")
        assert actual.dtype == raster.dtype
        np.testing.assert_array_equal(actual, raster, err_msg=f"global time {t}")


def pending(table):
    return {t: rows.tolist() for t, rows in enumerate(table) if rows.size}


def mark_apoptosis(obj, label, time):
    obj._z_slider.set_val(2)
    press(obj.PACP, "A")
    select(obj, label, time)
    press(obj.PACP, "enter")


def close_and_reopen(obj, expected, events):
    canvas = obj.PACP.fig.canvas
    canvas.callbacks.process("close_event", CloseEvent("close_event", canvas))
    assert_rasters(obj, expected)
    assert annotations(obj) == events
    assert pending(obj.label_correspondance_T) == {}
    assert pending(obj.label_correspondance_T_subs) == {}

    reopened = cellSegTrack(
        obj.path_to_data, obj.path_to_save, channels=[0],
        batch_args=obj._batch_args, plot_args=obj._plot_args,
    )
    reopened.load()
    assert_rasters(reopened, expected)
    assert annotations(reopened) == events
    assert [sorted(labels) for labels in reopened.unique_labels_T] == [
        [int(value) - 1 for value in np.unique(frame) if value] for frame in expected
    ]
    assert pending(reopened.label_correspondance_T) == {}
    assert pending(reopened.label_correspondance_T_subs) == {}
    return reopened


@pytest.mark.parametrize("navigate, unrelated, overlap", [
    pytest.param(True, False, 2, id="empty-save-and-navigate"),
    pytest.param(False, False, 1, id="empty-close-directly"),
    pytest.param(True, True, 1, id="nonempty-control"),
])
def test_delete_continuation_across_overlapping_batches(tracker, navigate, unrelated, overlap):
    survivor = {1: 1} if unrelated else {}
    new_label = 2 if unrelated else 1
    original = {0: 0, **survivor}
    continuation = {0: new_label, **survivor}
    initial = movie([original] * 7)
    edited = movie([original] * 2 + [survivor] * 3 + [original] * 2)
    finalized = movie([original] * 2 + [survivor] * 3 + [continuation] * 2)
    obj = tracker(initial, batch_size=3, batch_overlap=overlap)
    # Batch number of the window starting at frame 2.
    middle = 2 // (3 - overlap)

    mark_apoptosis(obj, 0, 1)
    obj.PACP.batch_scroll(2 * middle)
    mark_apoptosis(obj, 0, 6)
    obj.PACP.batch_scroll(-middle)
    mark_apoptosis(obj, 0, 3)
    assert obj.batch_times_list_global == [2, 3, 4]
    assert_rasters(obj, initial)
    assert annotations(obj) == ([[0, 1], [0, 6], [0, 3]], [])

    delete_whole_cell(obj, 0, 3)

    assert list(obj._labels) == list(survivor)
    assert_rasters(obj, initial)
    events = ([[0, 1], [new_label, 6]], [])
    assert annotations(obj) == events
    change = {5: [[0, new_label]], 6: [[0, new_label]]}
    assert int(obj._manual_max_label()) == new_label
    assert pending(obj.label_correspondance_T) == change
    assert pending(obj.label_correspondance_T_subs) == {}

    if navigate:
        for _ in range(2):
            press(obj.PACP, "u")
            assert_rasters(obj, edited)
            assert annotations(obj) == events
            assert pending(obj.label_correspondance_T) == {}
            assert pending(obj.label_correspondance_T_subs) == change
        obj.PACP.batch_scroll(middle)
        assert obj.batch_times_list_global == [4, 5, 6]
        assert_rasters(obj, finalized)
        assert pending(obj.label_correspondance_T_subs) == {}
        obj.PACP.batch_scroll(-2 * middle)
        assert obj.batch_times_list_global == [0, 1, 2]
        assert_rasters(obj, finalized)
        obj.PACP.batch_scroll(middle)
        assert obj.batch_times_list_global == [2, 3, 4]
        assert list(obj._labels) == list(survivor)
        assert annotations(obj) == events
        obj.PACP.batch_scroll(middle)
        assert_rasters(obj, finalized)

    close_and_reopen(obj, finalized, events)


@pytest.mark.parametrize("earlier", [False, True], ids=["entirely-empty", "earlier-survivor"])
def test_empty_batch_without_a_future_continuation(tracker, earlier):
    past = {0: 0} if earlier else {}
    obj = tracker(movie([past] * 2 + [{0: 0}] * 3 + [{}] * 2), batch_size=3)
    obj.PACP.batch_scroll(1)
    mark_apoptosis(obj, 0, 3)
    delete_whole_cell(obj, 0, 3)

    assert not obj.jitcells
    assert pending(obj.label_correspondance_T) == {}
    assert int(obj._manual_max_label()) == (0 if earlier else -1)
    expected = movie([past] * 2 + [{}] * 5)
    press(obj.PACP, "u")
    assert_rasters(obj, expected)
    obj.PACP.batch_scroll(1)
    assert not obj.jitcells
    close_and_reopen(obj, expected, ([], []))


def test_load_already_empty_batch_without_pending_changes(tracker):
    expected = movie([{0: 0}] * 2 + [{}] * 3 + [{0: 0}] * 2)
    obj = tracker(expected, batch_size=3)

    obj.PACP.batch_scroll(1)
    assert obj.batch_times_list_global == [2, 3, 4]
    assert not obj.jitcells
    assert pending(obj.label_correspondance_T) == {}
    assert pending(obj.label_correspondance_T_subs) == {}
    press(obj.PACP, "u")

    close_and_reopen(obj, expected, ([], []))


def test_delete_multiple_cells_until_batch_is_empty(tracker):
    pair = {0: 0, 1: 1}
    obj = tracker(movie([pair] * 5 + [{2: 2}, pair]), batch_size=3)
    obj.PACP.batch_scroll(2)
    obj._z_slider.set_val(2)
    press(obj.PACP, "M")
    for label, time in ((2, 5), (0, 6), (1, 6)):
        select(obj, label, time)
    press(obj.PACP, "enter")
    assert annotations(obj) == ([], [[[2, 5], [0, 6], [1, 6]]])
    obj.PACP.batch_scroll(-1)

    delete_whole_cell(obj, 0, 3)
    assert list(obj._labels) == [1]
    delete_whole_cell(obj, 1, 3)

    assert not obj.jitcells
    assert pending(obj.label_correspondance_T) == {6: [[0, 3], [1, 4]]}
    assert int(obj._manual_max_label()) == 4
    expected = movie([pair] * 2 + [{}] * 3 + [{2: 2}, {0: 3, 1: 4}])
    close_and_reopen(obj, expected, ([], [[[2, 5], [3, 6], [4, 6]]]))


def test_empty_save_preserves_an_unrelated_deferred_substitution(tracker):
    pair = {0: 0, 1: 1}
    initial = movie([pair] * 2 + [{1: 1}] * 2 + [{0: 0}] * 3 + [{1: 1}] + [pair] * 2)
    obj = tracker(initial, batch_size=3)
    obj.PACP.batch_scroll(1)
    delete_whole_cell(obj, 1, 3)
    obj.PACP.batch_scroll(1)
    assert obj.batch_times_list_global == [4, 5, 6]
    assert pending(obj.label_correspondance_T_subs) == {
        t: [[1, 2]] for t in (7, 8, 9)
    }

    delete_whole_cell(obj, 0, 5)
    assert not obj.jitcells
    press(obj.PACP, "u")

    assert pending(obj.label_correspondance_T) == {}
    assert pending(obj.label_correspondance_T_subs) == {
        7: [[1, 2]], 8: [[0, 3], [1, 2]], 9: [[0, 3], [1, 2]],
    }
    assert_rasters(obj, movie([pair] * 2 + [{}] * 5 + [{1: 1}] + [pair] * 2))
    expected = movie([pair] * 2 + [{}] * 5 + [{1: 2}] + [{0: 3, 1: 2}] * 2)
    close_and_reopen(obj, expected, ([], []))


def test_empty_save_compacts_a_continuation_to_its_first_label(tracker):
    obj = tracker(movie([{}] * 2 + [{0: 0}] * 5), batch_size=3)
    obj.PACP.batch_scroll(1)
    delete_whole_cell(obj, 0, 3)
    assert pending(obj.label_correspondance_T) == {5: [[0, 1]], 6: [[0, 1]]}
    assert int(obj._manual_max_label()) == 1

    press(obj.PACP, "u")

    assert pending(obj.label_correspondance_T) == {}
    assert pending(obj.new_label_correspondance_T) == {}
    assert pending(obj.label_correspondance_T_subs) == {}
    assert [list(labels) for labels in obj.unique_labels_T] == [[]] * 5 + [[0], [0]]
    assert int(obj._manual_max_label()) == 0
    close_and_reopen(obj, movie([{}] * 5 + [{0: 0}] * 2), ([], []))
