from pathlib import Path

import numpy as np
import pytest
from numba.typed import List

from test_cell_discontinuities import press
from test_join_cells import paint, rectangle, tracker
from test_temporal_merge import POINTS, annotations, cell_state, select


def paint_cell(frame, label):
    x, y = POINTS[label]
    for z in (1, 2):
        paint(frame, label, z, rectangle(x - 1, y - 1, 3, 3))


def delete_whole_cell(obj, label, time):
    actions = obj.PACP
    before = obj.nactions
    obj._z_slider.set_val(2)
    press(actions, "D")
    select(obj, label, time)
    assert actions.list_of_cells == [[label, 0, 0]]
    press(actions, "enter")
    assert actions.current_state is None
    assert not actions.list_of_cells
    assert obj.nactions == before + 1


def check_saved_observations(obj, frames, events):
    for time, frame in enumerate(frames):
        np.testing.assert_array_equal(np.load(Path(obj.path_to_save) / f"{time}.npy"), frame)
    apoptosis, mitoses = events
    for label, time in apoptosis + [member for event in mitoses for member in event]:
        assert np.any(frames[time] == label + 1)


@pytest.mark.parametrize("apoptosis, mitoses", [
    pytest.param([], [], id="unannotated"),
    pytest.param([[3, 1]], [], id="apoptosis"),
    pytest.param([], [[[3, 1], [0, 2], [1, 2]]], id="mother"),
    pytest.param([], [[[0, 1], [3, 2], [1, 2]]], id="daughter"),
    pytest.param(
        [[3, 1], [3, 3]],
        [[[3, 0], [0, 1], [1, 1]], [[0, 2], [3, 3], [1, 3]]],
        id="multiple-events",
    ),
])
def test_gui_whole_cell_deletion_cleans_annotations(tracker, apoptosis, mitoses):
    frames = np.zeros((6, 5, 16, 16), dtype=np.uint16)
    for frame in frames:
        for label in range(4):
            paint_cell(frame, label)
    obj = tracker(frames)
    actions = obj.PACP
    obj._z_slider.set_val(2)
    unrelated = ([[2, 3]], [[[0, 4], [1, 5], [2, 5]]]) if apoptosis or mitoses else ([], [])
    for label, time in apoptosis + unrelated[0]:
        press(actions, "A")
        select(obj, label, time)
        press(actions, "enter")
    for event in mitoses + unrelated[1]:
        press(actions, "M")
        for label, time in event:
            select(obj, label, time)
        press(actions, "enter")
    assert annotations(obj) == (apoptosis + unrelated[0], mitoses + unrelated[1])
    remaining = cell_state(obj)
    del remaining[3]

    delete_whole_cell(obj, 3, 2)

    assert cell_state(obj) == remaining
    after_edit = annotations(obj)
    obj.update_labels(backup=False)
    obj.load()
    assert cell_state(obj) == remaining
    assert (after_edit, annotations(obj)) == (unrelated, unrelated)
    frames[frames == 4] = 0
    check_saved_observations(obj, frames, unrelated)


def test_whole_cell_deletion_preserves_annotations_outside_the_batch(tracker):
    frames = np.zeros((10, 5, 16, 16), dtype=np.uint16)
    for time, labels in enumerate([
        [0, 1, 2], [1, 3], [3], [], [0, 3], [2, 3], [], [0], [2, 3], [3],
    ]):
        for label in labels:
            paint_cell(frames[time], label)
    obj = tracker(frames, batch_size=4)
    obj.PACP.batch_scroll(1)
    assert obj.batch_times_list_global == [3, 4, 5, 6]
    for event in ([3, 2], [3, 4], [0, 4], [3, 5], [3, 9]):
        obj.apoptotic_events.append(List(event))
    for event in (
        [[0, 0], [1, 1], [3, 1]], [[0, 4], [2, 5], [3, 5]], [[0, 7], [2, 8], [3, 8]],
    ):
        obj.mitotic_events.append(List([List(member) for member in event]))
    remaining = cell_state(obj)
    del remaining[3]

    delete_whole_cell(obj, 3, 4)

    assert cell_state(obj) == remaining
    assert {t: table.tolist() for t, table in enumerate(obj.label_correspondance_T) if table.size} == {
        8: [[3, 4]], 9: [[3, 4]],
    }
    expected = ([[3, 2], [0, 4], [4, 9]], [[[0, 0], [1, 1], [3, 1]], [[0, 7], [2, 8], [4, 8]]])
    after_edit = annotations(obj)
    obj.update_labels_batches()
    obj.load()
    assert (after_edit, annotations(obj)) == (expected, expected)
    frames[4:6][frames[4:6] == 4] = 0
    frames[8:][frames[8:] == 4] = 5
    check_saved_observations(obj, frames, expected)
