from pathlib import Path

import numpy as np
from numba.typed import List
import pytest

from qlivecell.celltrack.core.tools.save_tools import read_split_times
from test_cell_discontinuities import observations, press
from test_join_cells import paint, plane_cells, rectangle, tracker
from test_manual_polygon_geometry import draw_box_on_subplot
from test_outline_boundaries import reference_boundary, xy_array


def box(x, y, width=4, height=4):
    return np.array([(x, y), (x + width - 1, y), (x + width - 1, y + height - 1),
                     (x, y + height - 1)], dtype=np.uint16)


def addition_state(obj):
    cells = [
        (cell.label, observations([cell]), cell.centers_weight.tobytes(),
         tuple(tuple(frame.tobytes() for frame in getattr(cell, name))
               for name in ("centers", "centersi", "centersj", "centers_all_weight")),
         tuple(tuple(center.tobytes() for center in frame) for frame in cell.centers_all))
        for cell in obj.jitcells
    ]
    return (
        cells, [cell.label for cell in obj.jitcells_selected],
        obj.max_label, list(obj.max_label_T), list(obj._labels), list(obj._labels_selected),
        [list(labels) for labels in obj.unique_labels_T],
        [[list(plane) for plane in frame] for frame in obj.ctattr.Labels],
        list(obj.blocked_cells), [list(event) for event in obj.apoptotic_events],
        [[list(member) for member in event] for event in obj.mitotic_events],
        [table.tobytes() for table in obj.label_correspondance_T],
        [table.tobytes() for table in obj.label_correspondance_T_subs],
        obj.nactions, [list(action) for action in obj._tz_actions],
        obj._masks_stack.tobytes(), obj._outlines_stack.tobytes(),
        {p.name: p.read_bytes() for p in Path(obj.path_to_save).glob("*.npy")},
    )


@pytest.mark.parametrize(
    "kind, x, y, width, height, t, z",
    [
        ("separate", 10, 10, 4, 4, 0, 2),
        ("adjacent", 7, 3, 4, 4, 0, 2),
        ("hole", 5, 5, 3, 3, 0, 2),
        ("different-time", 3, 3, 4, 4, 1, 2),
        ("different-z", 3, 3, 4, 4, 0, 3),
    ],
)
def test_addition_accepts_unowned_pixels(tracker, kind, x, y, width, height, t, z):
    frames = np.zeros((3, 5, 16, 16), dtype=np.uint16)
    original = rectangle(3, 3, 4, 4)
    if kind == "hole":
        original = rectangle(3, 3, 7, 7) - rectangle(5, 5, 3, 3)
    paint(frames[0], 0, 2, original)
    obj = tracker(frames)
    before = observations(obj.jitcells)

    obj.append_cell_from_outlines_t([box(x, y, width, height)], [z], t)

    existing, added = obj.jitcells
    assert observations([existing]) == before
    expected = xy_array(rectangle(x, y, width, height))
    mask, outline = plane_cells(obj.jitcells, t, z)[added.label]
    np.testing.assert_array_equal(mask, expected)
    np.testing.assert_array_equal(outline, reference_boundary(expected))
    paint(frames[t], added.label, z, rectangle(x, y, width, height))
    obj.update_labels(backup=False)
    np.testing.assert_array_equal(
        read_split_times(obj.path_to_save, range(3), extension=".npy"), frames
    )


@pytest.mark.parametrize(
    "kind, match",
    [
        ("partial", r"cell 0 at time 2, z 2, XY \(5, 4\)"),
        ("complete", r"cell 0 at time 2, z 2, XY \(3, 3\)"),
        ("multiple", r"cell 0 at time 2, z 2, XY \(5, 4\)"),
        ("hidden", r"cell 0 at time 2, z 2, XY \(5, 4\)"),
        ("last-plane", r"cell 0 at time 2, z 2, XY \(5, 4\)"),
        ("last-time", r"cell 0 at time 2, z 2, XY \(5, 4\)"),
        ("from-cell", r"cell 0 at time 2, z 2, XY \(3, 3\)"),
    ],
)
def test_overlap_rejects_whole_addition_without_changes(tracker, kind, match):
    frames = np.zeros((3, 5, 16, 16), dtype=np.uint16)
    paint(frames[2], 0, 2, rectangle(3, 3, 4, 4))
    paint(frames[2], 1, 2, rectangle(9, 3, 4, 4))
    obj = tracker(frames)
    obj.apoptotic_events.append(List([0, 2]))
    obj.mitotic_events.append(List([List([0, 0]), List([1, 2]), List([0, 2])]))
    obj.label_correspondance_T[2] = np.array([[1, 5]], dtype=np.uint16)
    obj.label_correspondance_T_subs[2] = np.array([[1, 6]], dtype=np.uint16)
    if kind == "hidden":
        obj.jitcells_selected = List([obj.jitcells[1]])
        obj.blocked_cells.append(0)
        obj._masks_stack.fill(0)
        obj._outlines_stack.fill(0)
    before = addition_state(obj)
    polygon = box(5, 4)

    with pytest.raises(ValueError, match=match):
        if kind == "last-plane":
            obj.append_cell_from_outlines_t([polygon, polygon], [1, 2], 2)
        elif kind == "last-time":
            obj.append_cell_from_outlines([[polygon], [polygon]], [[2], [2]], [1, 2])
        elif kind == "from-cell":
            candidate = obj.jitcells[0].copy()
            candidate.masks[0][0] = candidate.masks[0][0][::-1].copy()
            obj.append_cell_from_cell(candidate)
        else:
            if kind == "complete":
                polygon = box(3, 3)
            if kind == "multiple":
                polygon = box(5, 4, width=6)
            obj.append_cell_from_outlines_t([polygon], [2], 2)

    assert addition_state(obj) == before
    if kind == "from-cell":
        assert candidate.label == 0


@pytest.mark.parametrize("mode", ["points", "lasso"])
def test_gui_overlap_keeps_draft_and_allows_corrected_addition(tracker, capsys, mode):
    frames = np.zeros((5, 5, 16, 16), dtype=np.uint16)
    for frame in frames:
        paint(frame, 0, 2, rectangle(3, 3, 4, 4))
    obj = tracker(frames, batch_size=3)
    actions = obj.PACP
    actions.batch_scroll(1)
    obj._time_slider.set_val(4)
    obj._z_slider.set_val(2)
    assert (actions.t, actions.tg) == (1, 3)
    obj._err_corr_args["line_builder_mode"] = mode
    actions.fig.canvas.draw()
    press(actions, "a")
    draw_box_on_subplot(actions, mode, 5, 4, 0)
    builder = actions.linebuilder
    before = addition_state(obj)

    press(actions, "enter")

    assert "overlaps cell 0 at time 3, z 2, XY (5, 4)" in capsys.readouterr().out
    assert addition_state(obj) == before
    assert actions.current_state == "add"
    assert actions.linebuilder is builder
    if mode == "points":
        assert len(builder.xss[1][2]) == 4
        press(actions, "escape")
        press(actions, "a")
    else:
        assert len(builder.vertices[1][2]) == 5

    mask = draw_box_on_subplot(actions, mode, 9, 3, 0)
    press(actions, "enter")
    assert actions.current_state is None
    added, = [cell for cell in obj.jitcells if cell.label != 0]
    np.testing.assert_array_equal(plane_cells(obj.jitcells, 1, 2)[added.label][0], mask)
    frames[3, 2, mask[:, 1], mask[:, 0]] = added.label + 1
    press(actions, "u")
    np.testing.assert_array_equal(
        read_split_times(obj.path_to_save, range(5), extension=".npy"), frames
    )
