import matplotlib.pyplot as plt
from matplotlib.backend_bases import KeyEvent, MouseEvent
import numpy as np
import pytest

from qlivecell.celltrack.core.tools.save_tools import read_split_times
from qlivecell.celltrack.core.tools.tools import mask_from_outline
from test_cell_discontinuities import check_caches, make_tracker, observations, press
from test_join_cells import plane_cells, rectangle, right_click
from test_outline_boundaries import reference_boundary, xy_array


@pytest.mark.parametrize(
    "vertices, shape, points",
    [
        pytest.param([(0, 0), (5, 0), (5, 3), (0, 3)], (4, 6),
                     rectangle(0, 0, 6, 4), id="non-square-edges"),
        pytest.param([(2, 1), (6, 1), (6, 2), (3, 2), (3, 5), (2, 5)], (6, 8),
                     rectangle(2, 1, 5, 2) | rectangle(2, 3, 2, 3), id="concave"),
        pytest.param([(1, 1), (4, 1), (1, 4)], (5, 6),
                     {(x, y) for y in range(1, 5) for x in range(1, 6 - y)},
                     id="diagonal"),
        pytest.param([(1, 1), (5, 5), (5, 6), (1, 2)], (7, 6),
                     {(x, x + offset) for x in range(1, 6) for offset in (0, 1)},
                     id="thin-diagonal"),
        pytest.param([(2, 2), (3, 2), (2, 3)], (5, 5),
                     {(2, 2), (3, 2), (2, 3)}, id="tiny"),
        pytest.param([(1, 1), (2, 1), (8, 1), (5, 4), (1, 8)], (9, 10),
                     {(x, y) for y in range(1, 9) for x in range(1, 10 - y)},
                     id="uneven-spacing"),
        pytest.param([(1, 1), (5, 5), (1, 5), (5, 1)], (7, 7),
                     {(x, y) for y in range(1, 6)
                      for x in range(3 - abs(y - 3), 4 + abs(y - 3))},
                     id="self-crossing"),
        pytest.param([(1, 1), (4, 1), (4, 4), (1, 4)] * 2, (6, 6),
                     {(1, 1), (4, 1), (4, 4), (1, 4)}, id="retraced"),
        pytest.param([(65533, 65534), (65535, 65534), (65535, 65535), (65533, 65535)],
                     (65536, 65536), rectangle(65533, 65534, 3, 2),
                     id="uint16-edge"),
    ],
)
def test_polygon_fill_includes_edges_in_either_direction(vertices, shape, points):
    vertices = np.asarray(vertices)
    expected = xy_array(points)
    for outline in (vertices, vertices[::-1]):
        mask = mask_from_outline(outline, shape)
        np.testing.assert_array_equal(mask, expected)
        assert mask.dtype == np.uint16
        assert mask.flags.c_contiguous


@pytest.mark.parametrize(
    "vertex, shape, message",
    [
        ((-1, 1), (5, 7), "outside the image"),
        ((7, 1), (5, 7), "outside the image"),
        ((1, 5), (5, 7), "outside the image"),
        ((65536, 1), (5, 65537), "outside the image"),
        ((1.5, 1), (5, 7), "native pixel grid"),
        ((np.nan, 1), (5, 7), "finite vertices"),
    ],
)
def test_polygon_rejects_invalid_coordinates(vertex, shape, message):
    with pytest.raises(ValueError, match=message):
        mask_from_outline([(1, 1), (3, 2), vertex], shape)


@pytest.fixture
def manual_tracker(tmp_path, request):
    request.addfinalizer(lambda: plt.close("all"))
    return make_tracker(tmp_path, total_times=3)


@pytest.mark.parametrize("mode", ["points", "lasso"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("scale", [1.0, 0.875, 0.66, 0.5])
def test_gui_draws_ordered_polygon_and_reloads_exact_geometry(manual_tracker, mode, reverse, scale):
    obj = manual_tracker
    if scale != 1.0:
        plt.close(obj.PACP.fig)
        obj.plot(plot_args={**obj._plot_args, "plot_scale": scale},
                 update_labels=False, block_plot=False)
        press(obj.PACP, "enter")
    actions = obj.PACP
    t, z = 2, 2
    actions.time_scroll_regular(t - actions.t)
    obj._z_slider.set_val(z)
    obj._err_corr_args["line_builder_mode"] = mode
    actions.fig.canvas.draw()
    vertices = [(8, 2), (13, 2), (13, 5), (10, 5), (10, 10), (8, 10)]
    sy, sx = obj._plot_args["mask_scale_yx"]
    vertices = [((x + 0.5) * sx - 0.5, (y + 0.5) * sy - 0.5) for x, y in vertices]
    if reverse:
        vertices.reverse()
    if mode == "lasso":
        vertices.insert(2, vertices[1])

    press(actions, "a")
    for i, vertex in enumerate(vertices):
        event = "motion_notify_event" if i and mode == "lasso" else "button_press_event"
        right_click(actions, vertex, event)
    if mode == "lasso":
        right_click(actions, vertices[0], "button_release_event")
    press(actions, "enter")

    expected = xy_array(rectangle(8, 2, 6, 4) | rectangle(8, 6, 3, 5))
    expected_outline = reference_boundary(expected)
    mask, outline = plane_cells(obj.jitcells, t, z)[1]
    np.testing.assert_array_equal(mask, expected)
    np.testing.assert_array_equal(outline, expected_outline)

    press(actions, "u")
    obj.init_batch_cells()
    mask, outline = plane_cells(obj.jitcells, t, z)[1]
    np.testing.assert_array_equal(mask, expected)
    np.testing.assert_array_equal(outline, expected_outline)


@pytest.mark.parametrize(
    "mode, batch, t, z_round, subplot",
    [
        pytest.param("lasso", 0, 0, 2, None, id="first-frame"),
        pytest.param("lasso", 0, 1, 0, None, id="middle-frame"),
        pytest.param("lasso", 0, 2, 4, None, id="final-frame"),
        pytest.param("lasso", 1, 0, 3, None, id="later-batch"),
        pytest.param("lasso", 0, 2, 1, 0, id="first-subplot"),
        pytest.param("lasso", 1, 1, 2, 1, id="second-subplot-later-batch"),
        pytest.param("points", 1, 1, 2, None, id="points"),
        pytest.param("points", 0, 1, 0, 1, id="points-subplot"),
    ],
)
def test_gui_drawing_starts_at_selected_observation(tmp_path, request, mode, batch, t, z_round, subplot):
    request.addfinalizer(lambda: plt.close("all"))
    layout = (1, 1) if subplot is None else (1, 2)
    obj = make_tracker(tmp_path, total_times=5, batch_size=3, plot_layout=layout)
    actions = obj.PACP
    if batch:
        actions.batch_scroll(batch)
    assert obj.batch_times_list_global == list(range(2 * batch, 2 * batch + 3))
    global_t = 2 * batch + t
    obj._time_slider.set_val(global_t + 1)
    obj._z_slider.set_val(z_round)
    assert (actions.t, actions.tg) == (t, global_t)
    obj._err_corr_args["line_builder_mode"] = mode
    canvas = actions.fig.canvas
    canvas.draw()
    before = observations(obj.jitcells)
    times = range(obj.total_times)
    expected_raster = read_split_times(obj.path_to_save, times, extension=".npy")

    vertices = [(9, 3), (12, 3), (12, 6), (9, 6)]
    axis_index = 0 if subplot is None else subplot
    z = z_round + axis_index
    ax = actions.ax[axis_index]
    press(actions, "a")
    if subplot is not None:
        x, y = ax.transData.transform(vertices[0])
        event = MouseEvent("button_press_event", canvas, x, y, button=1, dblclick=True)
        canvas.callbacks.process(event.name, event)
    assert actions.ax_sel is ax
    builder = actions.linebuilder
    initial_observation = builder.t, builder.z
    for i, vertex in enumerate(vertices):
        event = "motion_notify_event" if i and mode == "lasso" else "button_press_event"
        right_click(actions, vertex, event, subplot=axis_index)
    if mode == "lasso":
        right_click(actions, vertices[0], "button_release_event", subplot=axis_index)
    press(actions, "enter")

    existing, added = obj.jitcells
    assert list(added.times) == [t]
    assert [list(planes) for planes in added.zs] == [[z]]
    assert initial_observation == (t, z)
    assert observations([existing]) == before
    mask = xy_array(rectangle(9, 3, 4, 4))
    np.testing.assert_array_equal(added.masks[0][0], mask)
    press(actions, "u")
    expected_raster[global_t, z, mask[:, 1], mask[:, 0]] = added.label + 1
    np.testing.assert_array_equal(
        read_split_times(obj.path_to_save, times, extension=".npy"), expected_raster
    )


def draw_box_on_subplot(actions, mode, x, y, subplot):
    vertices = [(x, y), (x + 3, y), (x + 3, y + 3), (x, y + 3)]
    for i, vertex in enumerate(vertices):
        event = "motion_notify_event" if i and mode == "lasso" else "button_press_event"
        right_click(actions, vertex, event, subplot=subplot)
    if mode == "lasso":
        right_click(actions, vertices[0], "button_release_event", subplot=subplot)
    return xy_array(rectangle(x, y, 4, 4))


def scroll_during_drawing(actions, button, key=None):
    canvas = actions.fig.canvas
    if key:
        canvas.callbacks.process("key_press_event", KeyEvent("key_press_event", canvas, key=key))
    x, y = actions.ax_sel.transData.transform((10, 4))
    event = MouseEvent("scroll_event", canvas, x, y, button=button)
    if actions.CTplot_args["wheel_motor"] == "smooth":
        motor = actions.motor_t if key == "control" else actions.motor_z
        before = actions.t, actions.cr
        for _ in range(6):
            canvas.callbacks.process(event.name, event)
        # Agg has no GUI timer. Dispatch the existing timer callback at fixed intervals.
        for _ in range(12):
            motor.last -= 0.05
            motor.timer._on_timer()
            if (actions.t, actions.cr) != before:
                break
        motor.stop()
    else:
        canvas.callbacks.process(event.name, event)
    if key:
        canvas.callbacks.process("key_release_event", KeyEvent("key_release_event", canvas, key=key))


@pytest.mark.parametrize(
    "mode, subplot, wheel_motor, finish",
    [
        pytest.param("points", None, "regular", "enter", id="points-regular"),
        pytest.param("lasso", 1, "regular", "enter", id="lasso-second-subplot"),
        pytest.param("points", 0, "smooth", "enter", id="points-first-subplot-smooth"),
        pytest.param("lasso", None, "smooth", "enter", id="lasso-smooth"),
        pytest.param("points", None, "regular", "escape", id="cancel-points"),
        pytest.param("lasso", 1, "regular", "escape", id="cancel-lasso"),
    ],
)
def test_gui_drawing_follows_navigation(tmp_path, request, mode, subplot, wheel_motor, finish):
    request.addfinalizer(lambda: plt.close("all"))
    layout = (1, 1) if subplot is None else (1, 2)
    obj = make_tracker(tmp_path, total_times=5, batch_size=3,
                       plot_layout=layout, wheel_motor=wheel_motor)
    actions = obj.PACP
    actions.batch_scroll(1)
    assert obj.batch_times_list_global == [2, 3, 4]
    obj._err_corr_args["line_builder_mode"] = mode
    axis_index = 0 if subplot is None else subplot
    canvas = actions.fig.canvas
    canvas.draw()
    before = observations(obj.jitcells)
    times = range(obj.total_times)
    expected_raster = read_split_times(obj.path_to_save, times, extension=".npy")

    press(actions, "a")
    if subplot is not None:
        x, y = actions.ax[subplot].transData.transform((9, 2))
        event = MouseEvent("button_press_event", canvas, x, y, button=1, dblclick=True)
        canvas.callbacks.process(event.name, event)
    builder = actions.linebuilder
    masks = {(0, axis_index): draw_box_on_subplot(actions, mode, 9, 2, axis_index)}

    obj._z_slider.set_val(1)
    masks[0, axis_index + 1] = draw_box_on_subplot(actions, mode, 10, 4, axis_index)
    scroll_during_drawing(actions, "up", key="control")
    assert (actions.t, actions.tg) == (1, 3)
    masks[1, axis_index + 1] = draw_box_on_subplot(actions, mode, 9, 8, axis_index)
    scroll_during_drawing(actions, "up")
    assert actions.cr == 0
    masks[1, axis_index] = draw_box_on_subplot(actions, mode, 10, 10, axis_index)
    obj._time_slider.set_val(3)

    active = builder.t, builder.z, actions.z
    if mode == "lasso":
        restored = builder.sc.get_offsets().copy()
        visible = builder.sc.get_visible()
    else:
        line = builder.lines[0][axis_index]
        restored = np.column_stack(line.get_data())
        visible = line.get_marker() == "o"
    press(actions, finish)
    assert not hasattr(actions, "linebuilder")
    if finish == "enter":
        existing, added = obj.jitcells
        assert observations([existing]) == before
        assert list(added.times) == [0, 1]
        assert [list(planes) for planes in added.zs] == [[axis_index, axis_index + 1]] * 2
        assert active == (0, axis_index, axis_index)
        assert visible
        np.testing.assert_allclose(restored[:4], [(9, 2), (12, 2), (12, 5), (9, 5)])
        for (t, z), mask in masks.items():
            saved_mask, _ = plane_cells(obj.jitcells, t, z)[added.label]
            np.testing.assert_array_equal(saved_mask, mask)
            expected_raster[t + 2, z, mask[:, 1], mask[:, 0]] = added.label + 1
    else:
        assert observations(obj.jitcells) == before
    press(actions, "u")
    np.testing.assert_array_equal(
        read_split_times(obj.path_to_save, times, extension=".npy"), expected_raster
    )


@pytest.mark.parametrize("mode", ["points", "lasso"])
def test_batch_change_cleans_up_unfinished_drawing(tmp_path, request, mode):
    request.addfinalizer(lambda: plt.close("all"))
    obj = make_tracker(tmp_path, total_times=5, batch_size=3)
    actions = obj.PACP
    obj._err_corr_args["line_builder_mode"] = mode
    times = range(obj.total_times)
    expected_raster = read_split_times(obj.path_to_save, times, extension=".npy")
    press(actions, "a")
    draw_box_on_subplot(actions, mode, 9, 2, 0)
    scroll_during_drawing(actions, "up", key="tab")
    assert obj.batch_times_list_global == [2, 3, 4]
    assert actions.current_state is None
    assert not hasattr(actions, "linebuilder")
    assert not hasattr(actions, "patch")
    np.testing.assert_array_equal(
        read_split_times(obj.path_to_save, times, extension=".npy"), expected_raster
    )


def test_navigation_during_lasso_stroke_keeps_completed_vertices(manual_tracker):
    obj = manual_tracker
    actions = obj.PACP
    obj._err_corr_args["line_builder_mode"] = "lasso"
    press(actions, "a")
    draw_box_on_subplot(actions, "lasso", 9, 2, 0)
    right_click(actions, (10, 8))
    right_click(actions, (13, 8), "motion_notify_event")
    right_click(actions, (13, 11), "motion_notify_event")
    obj._z_slider.set_val(1)
    right_click(actions, (10, 11), "button_release_event")
    obj._z_slider.set_val(0)
    press(actions, "enter")

    _, added = obj.jitcells
    assert list(added.times) == [0]
    assert list(added.zs[0]) == [0]
    np.testing.assert_array_equal(added.masks[0][0], xy_array(rectangle(9, 2, 4, 4)))


@pytest.mark.parametrize("method", ["centroid", "weighted_centroid"])
def test_both_append_methods_derive_outlines_and_center_caches(manual_tracker, method):
    obj = manual_tracker
    obj._seg_args["compute_center_method"] = method
    box = np.array([(8, 1), (12, 1), (12, 4), (8, 4)], dtype=np.uint16)
    triangle = np.array([(8, 1), (9, 1), (8, 2)], dtype=np.uint16)
    box_mask = xy_array(rectangle(8, 1, 5, 4))
    triangle_mask = xy_array({(8, 1), (9, 1), (8, 2)})

    obj.append_cell_from_outlines_t([triangle, box], [0, 1], 0)
    obj.append_cell_from_outlines([[triangle, box], [box]], [[2, 3], [2]], [1, 2])

    first, second = obj.jitcells[1:]
    assert list(first.times) == [0] and [list(zs) for zs in first.zs] == [[0, 1]]
    assert list(second.times) == [1, 2] and [list(zs) for zs in second.zs] == [[2, 3], [2]]
    for cell, expected in (
        (first, [[triangle_mask, box_mask]]),
        (second, [[triangle_mask, box_mask], [box_mask]]),
    ):
        for tid, masks in enumerate(expected):
            for zid, mask in enumerate(masks):
                np.testing.assert_array_equal(cell.masks[tid][zid], mask)
                np.testing.assert_array_equal(cell.outlines[tid][zid], reference_boundary(mask))
        check_caches([cell], obj.hyperstack[:, :, obj.analysis_channel], method)


@pytest.mark.parametrize("single_time", [False, True])
def test_later_collapsed_polygon_rejects_whole_drawing(manual_tracker, tmp_path, single_time):
    obj = manual_tracker
    box = np.array([(8, 1), (12, 1), (12, 4), (8, 4)], dtype=np.uint16)
    collapsed = np.array([(8, 1), (9, 2), (10, 3)], dtype=np.uint16)
    before = observations(obj.jitcells)
    before_labels = (obj.max_label, list(obj._labels), obj.nactions)
    rasters = sorted((tmp_path / "labels").glob("*.npy"))
    before_rasters = [path.read_bytes() for path in rasters]

    with pytest.raises(ValueError, match="must enclose an area"):
        if single_time:
            obj.append_cell_from_outlines_t([box, collapsed], [1, 2], 0)
        else:
            obj.append_cell_from_outlines([[box, collapsed]], [[1, 2]], [0])

    assert observations(obj.jitcells) == before
    assert len(obj.jitcells) == len(obj.jitcells_selected) == 1
    assert (obj.max_label, list(obj._labels), obj.nactions) == before_labels
    assert [path.read_bytes() for path in rasters] == before_rasters
