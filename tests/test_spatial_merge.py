from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numba.typed import List

from qlivecell.celltrack.core.tools.ct_tools import compute_labels_stack
from test_cell_discontinuities import check_caches, observations, press
from test_join_cells import paint, rectangle, right_click, tracker
from test_temporal_merge import annotations, cell_state


POINTS = {0: (4, 4), 1: (10, 4), 2: (4, 10), 3: (10, 10)}


def paint_cell(frame, label, planes):
    x, y = POINTS[label]
    for z in planes:
        paint(frame, label, z, rectangle(x - 1, y - 1, 3, 3))


def position(obj, time, z):
    obj._time_slider.set_val(time + 1)
    obj._z_slider.set_val(z + 1)
    obj.PACP.fig.canvas.draw()
    assert obj.PACP.tg == time


def pick(obj, label, time, z):
    position(obj, time, z)
    right_click(obj.PACP, POINTS[label])


def verify_cells(obj, frames):
    expected = frames[obj.batch_times_list_global]
    raster = compute_labels_stack(np.zeros_like(expected), obj.jitcells)
    np.testing.assert_array_equal(raster, expected)
    for cell in obj.jitcells:
        for zs in cell.zs:
            assert len(zs) == len(set(zs))
    check_caches(obj.jitcells, obj.hyperstack[:, :, obj.analysis_channel],
                 obj._seg_args["compute_center_method"])


def verify_reload(obj, frames):
    batch_number = obj.batch_number
    before = cell_state(obj)
    events = annotations(obj)
    obj.update_labels_batches()
    obj.load()
    if batch_number:
        obj.set_batch(batch_number=batch_number, update_labels=True)
    verify_cells(obj, frames)
    assert cell_state(obj) == before
    assert annotations(obj) == events
    for time, frame in enumerate(frames):
        np.testing.assert_array_equal(np.load(Path(obj.path_to_save) / f"{time}.npy"), frame)


def rejection_state(obj):
    actions = obj.PACP
    return (
        cell_state(obj), annotations(obj), list(obj.blocked_cells),
        obj.max_label, obj.max_label_batch, list(obj.max_label_T),
        list(obj._labels), list(obj._labels_selected),
        [list(frame) for frame in obj.unique_labels_T],
        [table.tobytes() for table in obj.label_correspondance_T],
        [table.tobytes() for table in obj.label_correspondance_T_subs],
        obj.nactions, list(map(tuple, obj._tz_actions)),
        obj._masks_stack.tobytes(), obj._outlines_stack.tobytes(),
        [list(pick) for pick in actions.list_of_cells], actions.current_state,
        actions.past_state, actions.CP,
        {p.name: p.read_bytes() for p in Path(obj.path_to_save).glob("*.npy")},
    )


@pytest.mark.parametrize("planes, picks", [
    pytest.param(((3, 4), (0, 1, 2)), ((1, 1), (0, 4)), id="ascending-interior-pick"),
    pytest.param(((3, 4), (0, 1, 2)), ((0, 4), (1, 1)), id="descending-interior-pick"),
    pytest.param(((0, 2), (1, 3)), ((1, 3), (0, 0)), id="interleaved"),
    pytest.param(((1,), (2,), (3,)), ((0, 1), (2, 3), (1, 2)), id="fill-gap-last"),
])
def test_gui_spatial_merge_uses_complete_plane_sets(tracker, planes, picks):
    frames = np.zeros((3, 5, 16, 16), dtype=np.uint16)
    for label, zs in enumerate(planes):
        paint_cell(frames[0], label, zs)
    obj = tracker(frames)
    original = observations(obj.jitcells)
    press(obj.PACP, "c")
    for label, z in picks:
        pick(obj, label, 0, z)
    assert obj.PACP.list_of_cells == [[label, z, 0] for label, z in picks]
    press(obj.PACP, "enter")

    assert obj.PACP.current_state is None
    assert obj._labels == [0]
    assert list(obj._get_cell(0).zs[0]) == sorted(z for zs in planes for z in zs)
    assert observations(obj.jitcells) == original
    frames[frames != 0] = 1
    verify_cells(obj, frames)
    verify_reload(obj, frames)


@pytest.mark.parametrize("second_time, error", [
    (0, "cells overlap in z"), (1, "cells must be selected on same time"),
], ids=["shared-plane-disjoint-masks", "different-times"])
def test_gui_spatial_merge_rejects_conflicting_pick(tracker, capsys, second_time, error):
    frames = np.zeros((3, 5, 16, 16), dtype=np.uint16)
    paint_cell(frames[0], 0, (1, 2))
    paint_cell(frames[second_time], 1, (2, 3))
    obj = tracker(frames)
    press(obj.PACP, "c")
    pick(obj, 0, 0, 1)
    pick(obj, 1, second_time, 3)
    assert error in capsys.readouterr().out
    assert obj.PACP.list_of_cells == [[0, 1, 0]]
    before = rejection_state(obj)
    press(obj.PACP, "enter")
    assert rejection_state(obj) == before


@pytest.mark.parametrize("deselect_middle", [False, True], ids=["gap", "deselect-middle"])
def test_gui_spatial_merge_rejects_gap_at_confirmation(tracker, capsys, deselect_middle):
    frames = np.zeros((4, 5, 16, 16), dtype=np.uint16)
    paint_cell(frames[0], 0, (1,) if deselect_middle else (0, 2))
    paint_cell(frames[0], 2, (3,))
    paint_cell(frames[0 if deselect_middle else 1], 1, (2,))
    obj = tracker(frames)
    obj.apoptotic_events.append(List([2, 0]))

    press(obj.PACP, "c")
    first_z = 1 if deselect_middle else 0
    pick(obj, 0, 0, first_z)
    if deselect_middle:
        pick(obj, 1, 0, 2)
    pick(obj, 2, 0, 3)
    if deselect_middle:
        pick(obj, 1, 0, 2)
    assert obj.PACP.list_of_cells == [[0, first_z, 0], [2, 3, 0]]
    before = rejection_state(obj)
    capsys.readouterr()
    press(obj.PACP, "enter")

    assert "cells must be contiguous over z" in capsys.readouterr().out
    assert rejection_state(obj) == before


@pytest.mark.parametrize("selection", [
    pytest.param([[0, 1, 0], [1, 1, 0]], id="shared-plane"),
    pytest.param([[0, 1, 0], [3, 2, 1]], id="different-times"),
    pytest.param([[0, 1, 0], [2, 2, 0], [3, 2, 0]], id="last-donor-missing"),
])
def test_spatial_merge_preflights_every_observation(tracker, selection):
    frames = np.zeros((3, 5, 16, 16), dtype=np.uint16)
    paint_cell(frames[0], 0, (1,))
    paint_cell(frames[0], 1, (1,))
    paint_cell(frames[0], 2, (2,))
    paint_cell(frames[1], 3, (2,))
    obj = tracker(frames)
    obj.apoptotic_events.append(List([2, 0]))
    press(obj.PACP, "c")
    before = rejection_state(obj)
    result = obj.combine_cells_z(SimpleNamespace(list_of_cells=selection, t=0))
    assert rejection_state(obj) == before
    assert result is False


@pytest.mark.parametrize("first, time", [(0, 0), (3, 4)], ids=["first-batch", "later-batch"])
def test_gui_spatial_merge_uses_recorded_time(tracker, first, time):
    frames = np.zeros((8, 5, 16, 16), dtype=np.uint16)
    if first:
        for label in POINTS:
            paint_cell(frames[0], label, (1,))
    paint_cell(frames[time], 0, (1,))
    paint_cell(frames[time], 1, (2,))
    for label in POINTS:
        paint_cell(frames[time + 1], label, (1,))
    obj = tracker(frames, batch_size=4)
    actions = obj.PACP
    if first:
        actions.batch_scroll(1)
    assert obj.batch_times_list_global[0] == first
    for event in ([1, time], [1, time + 1], [0, time]):
        obj.apoptotic_events.append(List(event))
    obj.mitotic_events.append(List([List([1, time]), List([2, time + 1]), List([3, time + 1])]))
    original = observations(obj.jitcells)

    press(actions, "c")
    pick(obj, 0, time, 1)
    pick(obj, 1, time, 2)
    position(obj, time + 1, 1)
    displayed_outlines = obj._outlines_stack[time + 1 - first].copy()
    press(actions, "enter")

    assert actions.tg == time + 1
    expected_color = np.rint(np.append(obj._plot_args["labels_colors"][0], 1) * 255).astype(np.uint8)
    np.testing.assert_array_equal(obj._outlines_stack[time - first, 2, 3, 10], expected_color)
    np.testing.assert_array_equal(obj._outlines_stack[time + 1 - first], displayed_outlines)
    assert annotations(obj) == ([[1, time + 1], [0, time]], [])
    assert observations(obj.jitcells) == original
    assert not any(table.size for table in obj.label_correspondance_T)
    frames[time][frames[time] == 2] = 1
    verify_cells(obj, frames)
    position(obj, time, 2)
    right_click(actions, POINTS[1])
    assert actions.list_of_cells == [[0, 2, time - first]]
    position(obj, time + 1, 1)
    right_click(actions, POINTS[1])
    assert [1, 1, time + 1 - first] in actions.list_of_cells
    verify_reload(obj, frames)


def test_spatial_merge_retires_donor_and_remaps_future_annotation(tracker):
    frames = np.zeros((8, 5, 16, 16), dtype=np.uint16)
    for label in POINTS:
        paint_cell(frames[0], label, (1,))
    paint_cell(frames[4], 0, (1,))
    paint_cell(frames[4], 1, (2,))
    paint_cell(frames[5], 2, (1,))
    paint_cell(frames[5], 3, (1,))
    paint_cell(frames[7], 1, (2,))
    obj = tracker(frames, batch_size=4)
    actions = obj.PACP
    actions.batch_scroll(1)
    obj.apoptotic_events.append(List([1, 4]))
    obj.apoptotic_events.append(List([1, 7]))
    obj.mitotic_events.append(List([List([1, 4]), List([2, 5]), List([3, 5])]))
    press(actions, "c")
    pick(obj, 0, 4, 1)
    pick(obj, 1, 4, 2)
    press(actions, "enter")

    assert obj.label_correspondance_T[7].tolist() == [[1, 4]]
    assert annotations(obj) == ([[4, 7]], [])
    frames[4][frames[4] == 2] = 1
    verify_cells(obj, frames)
    actions.batch_scroll(1)
    frames[7][frames[7] == 2] = 5
    verify_cells(obj, frames)
    assert annotations(obj) == ([[4, 7]], [])
    for time, frame in enumerate(frames):
        np.testing.assert_array_equal(np.load(Path(obj.path_to_save) / f"{time}.npy"), frame)
