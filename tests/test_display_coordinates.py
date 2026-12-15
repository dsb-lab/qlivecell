from decimal import Decimal
from fractions import Fraction
import json
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.plot.PA import get_cell_PACP, get_point_PACP
from qlivecell.celltrack.core.plot.plotting import check_and_fill_plot_args, check_stacks_for_plotting
from qlivecell.celltrack.core.tools.cell_tools import extract_jitcells_from_label_stack
from qlivecell.celltrack.core.tools.ct_tools import set_cell_color


@pytest.mark.parametrize("scale,display_yx", [(1.0, (8, 12)), (0.875, (7, 10)), (0.6, (5, 7)),
                                              (0.5, (4, 6)), (1/3, (3, 4)), (1e-100, (1, 1))])
def test_sparse_painting_and_picking_agree_with_native_sampling(scale, display_yx):
    labels = np.zeros((2, 2, 8, 12), dtype=np.uint16)
    labels[1, 1, [3, 4, 4], [4, 4, 5]] = 1
    labels[1, 1, [3, 2, 2], [8, 8, 9]] = 2
    labels[1, 1, [3, 3, 2], [5, 6, 6]] = 3
    labels[1, 1, 0, 0] = 4
    labels[1, 1, 7, 11] = 5
    cells = extract_jitcells_from_label_stack(labels)
    masks = [cell.masks[0][0] for cell in cells]

    plot_args = {"channels": [0], "plot_scale": scale}
    stack = check_stacks_for_plotting(None, labels[:, :, None], plot_args, 2, 2)
    assert stack.shape[2:] == display_yx
    overlay = np.zeros((*stack.shape, 1), dtype=np.uint8)
    panel = SimpleNamespace(ax=object(), _plot_stack=stack, _native_yx=(8, 12), t=1, z=1,
                            CTMasks=[[[], []], [[], masks]],
                            CTLabels=[[[], []], [[], list(range(5))]], CTblocked_cells=[])
    for cell in cells:
        set_cell_color(overlay, cell.masks, cell.times, cell.zs,
                       np.array([cell.label + 1], dtype=np.uint8), (8, 12), cell.times, -1)

    dy, dx = display_yx
    rows = [int((row + Fraction(1, 2)) * Fraction(8, dy)) for row in range(dy)]
    cols = [int((col + Fraction(1, 2)) * Fraction(12, dx)) for col in range(dx)]
    expected = labels[:, :, rows][:, :, :, cols]
    np.testing.assert_array_equal(overlay[..., 0], expected)
    for (row, col), value in np.ndenumerate(expected[1, 1]):
        event = SimpleNamespace(inaxes=panel.ax, xdata=col, ydata=row)
        assert get_cell_PACP(panel, event) == ((int(value)-1, 1) if value else (None, None))
        if value:
            panel.CTblocked_cells = [int(value)-1]
            assert get_cell_PACP(panel, event) == (None, None)
            assert get_cell_PACP(panel, event, block=False) == (int(value)-1, 1)
            panel.CTblocked_cells = []
    panel.t = 0
    assert get_cell_PACP(panel, SimpleNamespace(inaxes=panel.ax, xdata=0, ydata=0)) == (None, None)


@pytest.mark.parametrize("x,y,expected", [
    (-0.5, -0.5, (0, 0)),
    (np.nextafter(2.5, -np.inf), 1.5, (4, 4)),
    (2.5, 1.5, (6, 4)),
    (np.nextafter(6.5, -np.inf), np.nextafter(4.5, -np.inf), (11, 7)),
    (np.nextafter(-0.5, -np.inf), 0, None),
    (6.5, 0, None),
    (0, 4.5, None),
    (None, 0, None),
    (0, np.nan, None),
    (np.inf, 0, None),
])
def test_picker_validates_display_bounds_and_resolves_ties(x, y, expected):
    assert get_point_PACP((8, 12), (5, 7), SimpleNamespace(xdata=x, ydata=y)) == expected


def test_plot_and_replot_use_continuous_centers_for_all_markers(tmp_path):
    source = tmp_path / "source.ome.tif"
    image = np.arange(96, dtype=np.uint16).reshape(8, 12)
    tifffile.imwrite(source, image, ome=True, photometric="minisblack", metadata={"axes": "YX"})
    labels = np.zeros_like(image)
    labels[[3, 3, 4], [4, 5, 4]] = 1
    tracker = cellSegTrack(source, str(tmp_path / "results"),
                           segmentation_args={"compute_center_method": "centroid"})
    tracker.import_segmentation(labels, axes="YX")
    tracker.load()
    tracker.plot(plot_args={"plot_scale": 0.6}, update_labels=False, block_plot=False)
    try:
        assert tracker._z_slider.valmin == tracker._z_slider.valmax == 1
        assert tracker.PACP.z == 0
        # The mask centroid is (13/3, 10/3) in native XY.
        expected = ((13/3 + 0.5) * 7/12 - 0.5, (10/3 + 0.5) * 5/8 - 0.5)
        np.testing.assert_allclose(tracker._annotations[0].xy, expected)
        np.testing.assert_allclose(tracker._pos_scatters[0].get_offsets(), [expected])
        tracker.mitotic_events = [[[0, 0]]]
        tracker.apoptotic_events = [[0, 0]]
        tracker.replot(tracker.PACP)
        assert len(tracker._pos_scatters) == 3
        for marker in tracker._pos_scatters:
            np.testing.assert_allclose(marker.get_offsets(), [expected])
        np.testing.assert_allclose(tracker._annotations[0].xy, expected)
    finally:
        plt.close(tracker.PACP.fig)


@pytest.mark.parametrize("mode", ["points", "lasso"])
@pytest.mark.parametrize("left", [-0.5, np.nextafter(-0.5, -np.inf), 5.5, np.nan])
def test_polygon_quantizes_after_inversion_and_checks_display_bounds(mode, left):
    from qlivecell.celltrack.core.plot.GUI.pickers import LineBuilder_lasso
    from qlivecell.celltrack.core.tools.tools import mask_from_outline

    vertices = np.array([(left, -0.5), (1.5, -0.5), (1.5, 1.5), (-0.5, 1.5)])
    builder = SimpleNamespace(xss=[[vertices[:, 0]]], yss=[[vertices[:, 1]]],
                              vertices=[[[]]], t=0, z=0,
                              sc=SimpleNamespace(set_visible=lambda _: None, set_offsets=lambda _: None),
                              canvas=SimpleNamespace(draw_idle=lambda: None))
    if mode == "lasso":
        LineBuilder_lasso.onselect(builder, vertices)
        np.testing.assert_array_equal(builder.vertices[0][0], vertices)

    class PolygonCaptured(Exception):
        pass

    def append(polygons, zs, ts):
        assert (zs, ts) == ([[0]], [0])
        mask = mask_from_outline(polygons[0][0], (8, 12))
        np.testing.assert_array_equal(mask, [(x, y) for y in range(5) for x in range(5)])
        raise PolygonCaptured

    tracker = SimpleNamespace(times=1, slices=1, stack_dims=(8, 12),
                              plot_stacks=np.empty((1, 1, 4, 6), dtype=np.uint8),
                              _err_corr_args={"line_builder_mode": mode},
                              append_cell_from_outlines=append)
    action = SimpleNamespace(linebuilder=builder)
    if left == -0.5:
        with pytest.raises(PolygonCaptured):
            cellSegTrack.complete_add_cell(tracker, action)
    else:
        assert cellSegTrack.complete_add_cell(tracker, action) is False


@pytest.mark.parametrize("native,scale,expected", [
    ((1024, 1024), 0.5, (512, 512)),
    ((1024, 2048), np.float32(0.5), (512, 1024)),
    ((1024, 2048), 0.25, (256, 512)),
    ((1024, 2048), None, (1024, 2048)),
    ((5, 7), Fraction(1, 2), (2, 4)),
    ((5, 7), Decimal("0.6"), (3, 4)),
    ((3, 7), Decimal("0.499999999999999999"), (1, 3)),
    ((1, 11), 0.25, (1, 3)),
    ((11, 1), 0.25, (3, 1)),
    ((5, 7), np.nextafter(0.0, 1.0), (1, 1)),
    ((5, 7), np.int64(1), (5, 7)),
])
def test_plot_scale_derives_display_shape(native, scale, expected):
    requested = {} if scale is None else {"plot_scale": scale}
    resolved = check_and_fill_plot_args(requested, 1)
    stack = np.zeros((1, 1, 1, *native), dtype=np.uint8)
    display = check_stacks_for_plotting(None, stack, resolved, 1, 1)
    assert display.shape == (1, 1, *expected)
    assert resolved["mask_scale_yx"] == tuple(d / n for d, n in zip(expected, native))
    assert resolved["plot_scale"] == (1.0 if scale is None else scale)
    assert "mask_scale_yx" not in requested


@pytest.mark.parametrize("scale,error", [
    (True, TypeError), (False, TypeError), (np.bool_(True), TypeError),
    ("0.5", TypeError), (None, TypeError), ([0.5], TypeError),
    (np.array(0.5), TypeError), (0.5j, TypeError), (np.timedelta64(1, "s"), TypeError),
    (np.nan, ValueError), (np.inf, ValueError), (-np.inf, ValueError),
    (Decimal("sNaN"), ValueError), (0, ValueError), (-0.2, ValueError),
    (np.nextafter(1.0, 2.0), ValueError), (2, ValueError),
])
def test_invalid_plot_scale_is_rejected(scale, error):
    with pytest.raises(error, match="plot_scale"):
        check_and_fill_plot_args({"plot_scale": scale}, 1)


@pytest.mark.parametrize("file_name", ["info.json", "metadata.json"])
def test_obsolete_plot_dimensions_are_rejected_as_input_but_preserved_in_metadata(tmp_path, file_name):
    source = tmp_path / "source.ome.tif"
    image = np.arange(77, dtype=np.uint16).reshape(7, 11)
    tifffile.imwrite(source, image, ome=True, photometric="minisblack", metadata={"axes": "YX"})
    results = tmp_path / "results"
    legacy_plot_args = {"plot_stack_dims": [9, 21], "plot_layout": [1, 2], "plot_overlap": 1}
    with pytest.raises(ValueError, match="Use plot_scale"):
        cellSegTrack(source, str(results), plot_args=legacy_plot_args)

    tracker = cellSegTrack(source, str(results))
    labels = np.zeros_like(image)
    labels[3:5, 4:7] = 1
    tracker.import_segmentation(labels, axes="YX")
    path = results / "metadata.json"
    payload = json.loads(path.read_bytes())
    payload["args"]["plot_args"] = legacy_plot_args
    path = path.rename(results / file_name)
    path.write_text(json.dumps(payload))
    raster = (results / "0.npy").read_bytes()

    tracker = cellSegTrack(source, str(results))
    tracker.load()
    assert tracker.plot_stacks.shape[2:4] == (7, 11)
    with pytest.raises(ValueError, match="Use plot_scale"):
        tracker.plot(plot_args=legacy_plot_args)
    assert json.loads((results / "metadata.json").read_bytes())["args"]["plot_args"] == legacy_plot_args
    assert (results / "0.npy").read_bytes() == raster
    assert legacy_plot_args == {"plot_stack_dims": [9, 21], "plot_layout": [1, 2], "plot_overlap": 1}


def test_reused_plot_args_recalculate_rounded_dimensions():
    requested = {"plot_scale": 0.5}
    args = check_and_fill_plot_args(requested, 1)
    stack = np.zeros((1, 1, 1, 7, 11), dtype=np.uint8)
    for scale, shape in [(0.5, (4, 6)), (0.75, (5, 8)), (1, (7, 11)), (0.5, (4, 6))]:
        args["plot_scale"] = scale
        dims = check_stacks_for_plotting(None, stack, args, 1, 1).shape[2:4]
        assert dims == shape
        assert args["mask_scale_yx"] == (shape[0]/7, shape[1]/11)
    assert requested == {"plot_scale": 0.5}


@pytest.mark.parametrize("scale", [1.0, 0.6])
def test_single_view_navigation_keeps_selection_coordinates(tmp_path, request, scale):
    from matplotlib.backend_bases import MouseEvent

    from test_cell_discontinuities import make_tracker, press
    from test_join_cells import right_click

    request.addfinalizer(lambda: plt.close("all"))
    tracker = make_tracker(tmp_path, two_cells=True, total_times=5, batch_size=3)
    tracker._plot_args["plot_scale"] = scale
    actions = tracker.PACP
    actions.batch_scroll(1)
    assert len(actions.ax.images) == 3
    assert tracker._z_slider.valtext.get_text() == "1/5"

    tracker._z_slider.set_val(5)
    assert actions.z == 4 and tracker._z_title.get_text() == "z = 5"
    assert tracker._z_slider.valtext.get_text() == "5/5"
    np.testing.assert_array_equal(tracker._image_artist.get_array(), tracker.plot_stacks[0, 4])

    press(actions, "d")
    tracker._z_slider.set_val(3)
    sy, sx = tracker._plot_args["mask_scale_yx"]
    right_click(actions, ((4 + 0.5) * sx - 0.5, (4 + 0.5) * sy - 0.5))
    tracker._z_slider.set_val(4)
    right_click(actions, ((10 + 0.5) * sx - 0.5, (10 + 0.5) * sy - 0.5))
    assert actions.list_of_cells == [[0, 2, 0], [1, 3, 0]]
    actions.time_scroll_regular(1)
    assert (actions.t, actions.z) == (1, 3)
    assert actions.list_of_cells == [[0, 2, 0], [1, 3, 0]]
    np.testing.assert_array_equal(tracker._image_artist.get_array(), tracker.plot_stacks[1, 3])

    canvas = actions.fig.canvas
    x, y = tracker._z_slider.ax.transAxes.transform((0.5, 0.5))
    event = MouseEvent("button_press_event", canvas, x, y, button=3)
    assert event.inaxes is tracker._z_slider.ax
    canvas.callbacks.process(event.name, event)
    assert actions.list_of_cells == [[0, 2, 0], [1, 3, 0]]
    press(actions, "escape")
    assert actions.list_of_cells == [] and actions.z == 3
    tracker._z_slider.set_val(1)
    assert actions.z == 0


@pytest.mark.parametrize("key", ["plot_layout", "plot_overlap"])
def test_removed_subplot_settings_are_rejected(key):
    with pytest.raises(ValueError, match="The correction view displays one Z plane"):
        check_and_fill_plot_args({key: None}, 1)


def test_single_view_navigation_keeps_napari_batch_in_sync(tmp_path, request, monkeypatch):
    from test_cell_discontinuities import make_tracker

    napari = pytest.importorskip("napari")
    viewer = napari.components.ViewerModel(ndisplay=3)
    monkeypatch.setattr(napari, "Viewer", lambda **kwargs: viewer)
    monkeypatch.setattr(napari, "current_viewer", lambda: viewer)
    request.addfinalizer(lambda: plt.close("all"))
    request.addfinalizer(viewer.layers.clear)

    tracker = make_tracker(tmp_path, total_times=5, batch_size=3)
    actions = tracker.PACP
    actions.viewer3D()
    assert np.shares_memory(actions._napari_image_layers[0].data, tracker.plot_stacks)
    tracker._z_slider.set_val(4)
    actions.time_scroll_regular(1)
    assert (actions.t, actions.z) == (1, 3)
    assert np.shares_memory(actions._napari_image_layers[0].data, tracker.plot_stacks)
    tracker._plot_args["plot_scale"] = 0.6
    actions.batch_scroll(1)
    assert (actions.t, actions.tg, actions.z) == (0, 2, 3)

    image = actions._napari_image_layers[0]
    masks = actions._napari_mask_layers
    assert np.shares_memory(image.data, tracker.plot_stacks)
    assert image.data.shape == (3, 5, 10, 10)
    for layer in masks:
        assert layer.data.shape == (3, 5, 16, 16)
        np.testing.assert_allclose(image.data_to_world((-0.5,) * 4),
                                   layer.data_to_world((-0.5,) * 4))
        np.testing.assert_allclose(image.data_to_world(np.asarray(image.data.shape) - 0.5),
                                   layer.data_to_world(np.asarray(layer.data.shape) - 0.5))
    foreground = np.any([layer.data > 0 for layer in masks], axis=0)
    expected = np.zeros((3, 5, 16, 16), dtype=bool)
    expected[:, :, 3:7, 3:7] = True
    np.testing.assert_array_equal(foreground, expected)
