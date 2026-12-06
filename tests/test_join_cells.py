from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseEvent
import numpy as np
from numba.typed import List
import pytest

from qlivecell.celltrack.core.tools.cell_tools import (
    extract_jitcells_from_label_stack,
    outline_from_mask_nb,
    update_jitcell,
)
from qlivecell.celltrack.core.tools.input_tools import tif_reader_5D
from qlivecell.celltrack.core.tools.save_tools import read_split_times, save_4Dstack_labels
from test_cell_discontinuities import make_tracker, observations, press


def rectangle(x, y, width, height):
    return {(i, j) for j in range(y, y + height) for i in range(x, x + width)}


def paint(frame, label, z, points):
    x, y = zip(*points)
    frame[z, y, x] = label + 1


def plane_cells(cells, t, z):
    return {
        cell.label: (cell.masks[tid][zid], cell.outlines[tid][zid])
        for cell in cells for tid, time in enumerate(cell.times) if time == t
        for zid, plane in enumerate(cell.zs[tid]) if plane == z
    }


def coordinates(mask):
    return set(map(tuple, mask.tolist()))


@pytest.fixture
def tracker(tmp_path, request):
    request.addfinalizer(lambda: plt.close("all"))

    def load(frames, directory=tmp_path, **kwargs):
        obj = make_tracker(directory, total_times=len(frames), **kwargs)
        for index, frame in zip(obj.source_indices, frames):
            np.save(directory / "labels" / f"{index}.npy", frame)
        obj.init_batch()
        obj.update_label_attributes()
        return obj

    return load


@pytest.mark.parametrize(
    "first, second",
    [
        pytest.param(rectangle(2, 2, 3, 3), rectangle(5, 2, 3, 3), id="adjacent"),
        pytest.param(rectangle(2, 2, 3, 3), rectangle(9, 2, 3, 3), id="separated"),
        pytest.param({(2, 2)}, {(9, 2)}, id="singletons"),
        pytest.param(rectangle(2, 2, 3, 1), rectangle(6, 2, 3, 1), id="collinear"),
        pytest.param(rectangle(2, 2, 2, 5) | rectangle(4, 5, 3, 2), {(7, 5)}, id="concave"),
        pytest.param(rectangle(2, 2, 3, 3) | rectangle(9, 9, 2, 2), {(6, 2)}, id="disconnected"),
        pytest.param(rectangle(2, 2, 7, 7) - rectangle(4, 4, 3, 3), {(9, 5)}, id="hole"),
    ],
)
def test_join_uses_exact_mask_union(tracker, first, second):
    frames = np.zeros((3, 5, 16, 16), dtype=np.uint16)
    paint(frames[0], 0, 2, first)
    paint(frames[0], 1, 2, second)
    obj = tracker(frames)

    obj.join_cells(SimpleNamespace(list_of_cells=[[0, 2, 0], [1, 2, 0]]))

    (joined,) = obj.jitcells
    mask = joined.masks[0][0]
    np.testing.assert_array_equal(mask, sorted(first | second, key=lambda p: p[::-1]))
    assert mask.dtype == np.uint16
    assert mask.flags.c_contiguous
    np.testing.assert_array_equal(joined.outlines[0][0], outline_from_mask_nb(mask))


@pytest.mark.parametrize("mode", ["centroid", "weighted_centroid", "dark"])
def test_join_centers_use_all_pixels(tracker, mode):
    frames = np.zeros((3, 5, 16, 16), dtype=np.uint16)
    first, second = {(2, 2), (3, 2)}, {(10, 4), (11, 4)}
    for label, points in enumerate((first, second)):
        paint(frames[0], label, 2, points)
    obj = tracker(frames)
    obj._seg_args["compute_center_method"] = "centroid" if mode == "centroid" else "weighted_centroid"
    obj.hyperstack[0, 2, 0] = 0
    if mode == "weighted_centroid":
        obj.hyperstack[0, 2, 0, 2, [2, 3]] = 1
        obj.hyperstack[0, 2, 0, 4, [10, 11]] = 3

    obj.join_cells(SimpleNamespace(list_of_cells=[[0, 2, 0], [1, 2, 0]]))

    (joined,) = obj.jitcells
    center, weight = {
        "centroid": ([2, 6.5, 3], 4),
        "weighted_centroid": ([2, 8.5, 3.5], 8),
        "dark": ([2, 6.5, 3], 0),
    }[mode]
    np.testing.assert_array_equal(joined.centers[0], center)
    np.testing.assert_array_equal(joined.centers_all[0][0], center)
    assert joined.centers_weight[0] == joined.centers_all_weight[0][0] == weight
    assert coordinates(joined.masks[0][0]) == first | second
    assert tuple(center[1:]) not in first | second


def right_click(actions, point, name="button_press_event", subplot=0):
    canvas = actions.fig.canvas
    x, y = actions.ax[subplot].transData.transform(point)
    canvas.callbacks.process(name, MouseEvent(name, canvas, x, y, button=3))


def draw_box(obj, x, y, mode, t, z):
    actions = obj.PACP
    before = {cell.label for cell in obj.jitcells}
    press(actions, "a")
    vertices = [(x, y), (x + 4, y), (x + 4, y + 4), (x, y + 4)]
    for i, point in enumerate(vertices):
        name = "motion_notify_event" if i and mode == "lasso" else "button_press_event"
        right_click(actions, point, name)
    if mode == "lasso":
        right_click(actions, vertices[0], "button_release_event")
    press(actions, "enter")
    label, = {cell.label for cell in obj.jitcells} - before
    return label, coordinates(plane_cells(obj.jitcells, t, z)[label][0])


@pytest.mark.parametrize("mode", ["points", "lasso"])
def test_gui_draw_join_pick_extend_and_reload(tmp_path, tracker, mode):
    frames = np.zeros((3, 5, 16, 16), dtype=np.uint16)
    t, z = 2, 2
    unrelated = rectangle(7, 9, 2, 3)
    paint(frames[t], 0, z, unrelated)
    obj = tracker(frames)
    actions = obj.PACP
    actions.time_scroll_regular(t - actions.t)
    obj._z_slider.set_val(z)
    actions.fig.canvas.draw()
    obj._err_corr_args["line_builder_mode"] = mode
    unrelated_outline = plane_cells(obj.jitcells, t, z)[0][1].copy()

    first_label, first = draw_box(obj, 1, 8, mode, t, z)
    second_label, second = draw_box(obj, 10, 8, mode, t, z)
    press(actions, "j")
    right_click(actions, min(first))
    right_click(actions, min(second))
    assert actions.list_of_cells == [[first_label, z, t], [second_label, z, t]]
    press(actions, "enter")
    joined, = set(plane_cells(obj.jitcells, t, z)) - {0}
    assert coordinates(plane_cells(obj.jitcells, t, z)[joined][0]) == first | second

    third_label, third = draw_box(obj, 1, 1, mode, t, z)
    press(actions, "j")
    right_click(actions, min(first))
    assert actions.list_of_cells == [[joined, z, t]]
    right_click(actions, (6, 10))
    assert actions.list_of_cells == [[joined, z, t]]
    right_click(actions, min(second))
    assert actions.list_of_cells == []
    right_click(actions, min(second))
    right_click(actions, min(third))
    assert actions.list_of_cells == [[joined, z, t], [third_label, z, t]]
    press(actions, "enter")

    expected = first | second | third
    after = plane_cells(obj.jitcells, t, z)
    joined, = set(after) - {0}
    assert coordinates(after[joined][0]) == expected
    assert coordinates(after[0][0]) == unrelated
    np.testing.assert_array_equal(after[0][1], unrelated_outline)
    assert obj.nactions == 5
    assert obj._tz_actions == [[t, z]] * 5

    press(actions, "u")
    raster = read_split_times(obj.path_to_save, range(3), extension=".npy")
    export_info = SimpleNamespace(**vars(obj.CT_info), zresolution=obj.CT_info.voxel_size[0])
    save_4Dstack_labels(str(tmp_path) + "/", "joined", obj.jitcells, export_info)
    exported, _ = tif_reader_5D(str(tmp_path / "joined.tif"))
    np.testing.assert_array_equal(exported[:, :, 0], raster)
    obj.init_batch_cells()
    for reloaded in (obj.jitcells, extract_jitcells_from_label_stack(exported[:, :, 0])):
        masks = {label: coordinates(mask) for label, (mask, _) in plane_cells(reloaded, t, z).items()}
        assert masks.pop(0) == unrelated
        assert list(masks.values()) == [expected]
    assert raster[t, z, 10, 6] == 0


def test_join_preserves_other_planes_and_annotation_bookkeeping(tracker):
    frames = np.zeros((7, 5, 16, 16), dtype=np.uint16)
    first = rectangle(2, 2, 3, 3)
    second = rectangle(9, 9, 3, 3)
    for frame in frames:
        for z in (1, 2, 3):
            paint(frame, 0, z, first)
        paint(frame, 1, 2, second)
    obj = tracker(frames, batch_size=5)
    obj.apoptotic_events = List([List([label, t]) for label, t in
                                ((0, 2), (1, 1), (1, 2), (1, 3), (1, 6))])
    obj.mitotic_events = List([
        List([List([1, 3]), List([20, 4]), List([21, 4])]),
    ])
    before = observations(obj.jitcells)
    kept = {key: value for key, value in before.items() if key[:2] != (2, 2)}

    obj.join_cells(SimpleNamespace(list_of_cells=[[0, 2, 2], [1, 2, 2]]))

    merged, = [cell for cell in obj.jitcells if coordinates(cell.masks[0][0]) == first | second]
    assert list(merged.times) == [2]
    assert list(merged.zs[0]) == [2]
    assert observations([cell for cell in obj.jitcells if cell.label != merged.label]) == kept
    tail, = [cell for cell in obj.jitcells if list(cell.times) == [3, 4]]
    assert [list(event) for event in obj.apoptotic_events] == [
        [0, 2], [1, 1], [tail.label, 3], [tail.label, 6],
    ]
    assert [list(member) for member in obj.mitotic_events[0]] == [
        [tail.label, 3], [20, 4], [21, 4],
    ]
    for t in (5, 6):
        np.testing.assert_array_equal(obj.label_correspondance_T[t], [[1, tail.label]])
    assert obj._tz_actions == [[2, 2]]


def test_gui_join_rejects_conflicting_ownership_without_changes(tracker):
    frames = np.zeros((3, 5, 16, 16), dtype=np.uint16)
    for label, points in enumerate((rectangle(2, 2, 3, 3), rectangle(8, 2, 3, 3),
                                    rectangle(6, 7, 3, 3))):
        paint(frames[0], label, 2, points)
    obj = tracker(frames)
    other = obj._get_cell(2)
    other.masks[0][0] = np.vstack((other.masks[0][0], np.array([[3, 3]], dtype=np.uint16)))
    other.outlines[0][0] = outline_from_mask_nb(other.masks[0][0]).copy()
    update_jitcell(other, obj.hyperstack[:, :, 0], "weighted_centroid")
    obj.update_label_attributes()
    obj.apoptotic_events.append(List([2, 0]))
    obj.blocked_cells.append(2)

    actions = obj.PACP
    obj._z_slider.set_val(2)
    actions.fig.canvas.draw()
    press(actions, "j")
    right_click(actions, (2, 2))
    right_click(actions, (8, 2))
    assert actions.list_of_cells == [[0, 2, 0], [1, 2, 0]]
    picker = actions.CP

    def state():
        return (
            [(cell.label, observations([cell]), cell.centers[0].tobytes(),
              cell.centers_weight.tobytes()) for cell in obj.jitcells],
            tuple(cell.label for cell in obj.jitcells_selected),
            obj.max_label, list(obj.max_label_T), obj.nactions, list(obj._tz_actions),
            [list(event) for event in obj.apoptotic_events], list(obj.blocked_cells),
            [table.tobytes() for table in obj.label_correspondance_T],
            obj._masks_stack.tobytes(), obj._outlines_stack.tobytes(),
            {p.name: p.read_bytes() for p in Path(obj.path_to_save).glob("*.npy")},
        )

    before = state()
    with pytest.raises(ValueError, match="overlap an unselected cell"):
        press(actions, "enter")
    assert state() == before
    assert actions.current_state == "joi"
    assert actions.CP is picker
    assert actions.list_of_cells == [[0, 2, 0], [1, 2, 0]]
