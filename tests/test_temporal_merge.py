from pathlib import Path

import numpy as np
import pytest

from test_cell_discontinuities import check_caches, observations, press
from test_join_cells import paint, rectangle, right_click, tracker


POINTS = {0: (4, 4), 1: (10, 4), 2: (10, 10), 3: (4, 10), 4: (7, 7)}


def select(obj, label, time):
    actions = obj.PACP
    local_time = obj.batch_times_list_global.index(time)
    actions.time_scroll_regular(local_time - actions.t)
    actions.fig.canvas.draw()
    right_click(actions, POINTS[label])


def paint_cell(frame, label):
    x, y = POINTS[label]
    for z in (1, 2):
        paint(frame, label, z, rectangle(x - 1, y - 1, 3, 3))


def cell_state(obj):
    return {
        cell.label: (
            list(cell.times), [list(zs) for zs in cell.zs], observations([cell]),
            [center.tobytes() for center in cell.centers], cell.centers_weight.tobytes(),
            [[center.tobytes() for center in plane] for plane in cell.centers_all],
            [[array.tobytes() for array in getattr(cell, name)]
             for name in ("centersi", "centersj", "centers_all_weight")],
        )
        for cell in obj.jitcells
    }


def annotations(obj):
    return (
        [list(event) for event in obj.apoptotic_events],
        [[list(member) for member in event] for event in obj.mitotic_events],
    )


@pytest.mark.parametrize("labels, first", [([1, 0], 0), ([1, 0, 3], 3)],
                         ids=["two-cells", "three-cells-later-batch"])
def test_gui_temporal_merge_preserves_observations(tracker, labels, first):
    frames = np.zeros((first + 5, 5, 16, 16), dtype=np.uint16)
    for time, label in enumerate(labels, first):
        paint_cell(frames[time], label)
    paint_cell(frames[first + 1], 2)
    if first:
        # Preserve these labels through compaction when the GUI switches batches.
        for label in sorted([*labels, 2]):
            paint_cell(frames[0], label)
        paint_cell(frames[-1], labels[-1])
    obj = tracker(frames, batch_size=4)
    actions = obj.PACP
    if first:
        actions.batch_scroll(1)
    assert obj.batch_times_list_global[0] == first
    obj._z_slider.set_val(2)
    press(actions, "A")
    select(obj, labels[1], first + 1)
    press(actions, "enter")
    assert annotations(obj) == ([[labels[1], first + 1]], [])
    original = observations(obj.jitcells)
    unrelated = cell_state(obj)[2]
    nactions = obj.nactions

    press(actions, "C")
    for time, label in reversed(list(enumerate(labels, first))):
        select(obj, label, time)
    assert obj.list_of_cells == [[label, 2, t] for t, label in reversed(list(enumerate(labels)))]
    press(actions, "enter")

    assert not obj.list_of_cells
    assert actions.current_state is None
    assert set(obj._labels) == {labels[0], 2}
    assert list(obj._get_cell(labels[0]).times) == list(range(len(labels)))
    assert cell_state(obj)[2] == unrelated
    assert observations(obj.jitcells) == original
    assert annotations(obj) == ([[labels[0], first + 1]], [])
    assert obj.nactions == nactions + 1
    check_caches(obj.jitcells, obj.hyperstack[:, :, obj.channels_order[0]], "weighted_centroid")
    if first:
        assert obj.label_correspondance_T[-1].tolist() == [[labels[-1], labels[0]]]


@pytest.mark.parametrize("times, error", [
    pytest.param(((0,), (1,), (3,)), "not in consecutive times", id="three-cells-gap"),
    pytest.param(((0,), (1,), (2,), (4,)), "not in consecutive times", id="longer-selection-gap"),
    pytest.param(((0,), (1, 2), (2, 3)), "overlap in time", id="overlapping-tracks"),
])
def test_gui_rejected_temporal_merge_preserves_state(tracker, capsys, times, error):
    frames = np.zeros((7, 5, 16, 16), dtype=np.uint16)
    labels = [0, 1, *range(3, len(times) + 1)]
    for label, track_times in zip(labels, times):
        for time in track_times:
            paint_cell(frames[time], label)
    paint_cell(frames[1], 2)
    paint_cell(frames[6], 1)
    obj = tracker(frames, batch_size=6)
    actions = obj.PACP
    obj._z_slider.set_val(2)
    press(actions, "M")
    for label, time in ((0, 0), (1, 1), (2, 1)):
        select(obj, label, time)
    press(actions, "enter")
    press(actions, "A")
    select(obj, 1, 1)
    press(actions, "enter")
    expected_events = ([[1, 1]], [[[0, 0], [1, 1], [2, 1]]])
    assert annotations(obj) == expected_events

    press(actions, "C")
    for label, track_times in zip(labels, times):
        select(obj, label, track_times[-1])
    selection = [[label, 2, track_times[-1]] for label, track_times in zip(labels, times)]
    assert obj.list_of_cells == selection
    picker = actions.CP
    past_state = actions.past_state
    paths = sorted(Path(obj.path_to_save).glob("*.npy"))
    expected_cells = cell_state(obj)

    def bookkeeping():
        return (
            annotations(obj), list(obj.blocked_cells), obj.max_label, list(obj.max_label_T),
            obj.max_label_batch, list(obj._labels), list(obj._labels_selected),
            [list(frame) for frame in obj.unique_labels_T],
            [table.tobytes() for table in obj.label_correspondance_T],
            [table.tobytes() for table in obj.label_correspondance_T_subs],
            obj.nactions, list(map(tuple, obj._tz_actions)),
            obj._masks_stack.tobytes(), obj._outlines_stack.tobytes(),
            [path.read_bytes() for path in paths],
        )

    before = bookkeeping()
    press(actions, "enter")

    assert error in capsys.readouterr().out
    assert cell_state(obj) == expected_cells
    assert bookkeeping() == before
    assert obj.list_of_cells == selection
    assert actions.current_state == "Com"
    assert actions.past_state == past_state
    assert actions.CP is picker

    press(actions, "escape")
    obj.update_labels_batches()
    obj.load()
    assert cell_state(obj) == expected_cells
    assert annotations(obj) == expected_events
    for time, frame in enumerate(frames):
        np.testing.assert_array_equal(np.load(Path(obj.path_to_save) / f"{time}.npy"), frame)
