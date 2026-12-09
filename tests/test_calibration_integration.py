from contextlib import nullcontext
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree

import matplotlib.pyplot as plt
import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack, separate_times_hyperstack, tif_reader_5D
from qlivecell.celltrack.core.plot import PA, napari_tools
from qlivecell.celltrack.core.tools import input_tools
from qlivecell.celltrack.core.tools.save_tools import save_CT_info
from qlivecell.celltrack.core.tools.stack_tools import isotropize_stackRGB
from qlivecell.celltrack.core.tracking import tracking
from qlivecell.celltrack.core.training.trainining import generate_set


@pytest.mark.parametrize("slices,directory,fields,manual,expected,last_clock", [
    (1, False, {}, None, [None, None, None], "FRAME 5/5"),
    (1, False, {"PhysicalSizeY": .30, "PhysicalSizeX": .20, "TimeIncrement": 30},
     None, [None, .30, .20], "TIME = 120 s"),
    (2, False, {}, None, [None, None, None], "FRAME 5/5"),
    (2, False, {"PhysicalSizeZ": 1.5}, None, [1.5, None, None], "FRAME 5/5"),
    (2, True, {"PhysicalSizeZ": 1.5, "PhysicalSizeY": .30, "PhysicalSizeX": .25},
     {"voxel_size_um": (None, None, .20), "elapsed_times_s": [5, 35, 75, 120, 145],
      "override_metadata": True}, [1.5, .30, .20], "TIME = 140 s"),
])
def test_native_workflow_and_clock(tmp_path, slices, directory, fields, manual, expected, last_clock):
    image = np.zeros((5, slices, 8, 12), dtype=np.uint16)
    for t in range(5):
        image[t, :, 2:5, 2+t:5+t] = 1000
    source = tmp_path / ("images" if directory else "movie.ome.tif")
    if directory:
        source.mkdir()
        files = [source / f"{10+t}.ome.tif" for t in range(5)]
        for t, path in enumerate(files):
            tifffile.imwrite(path, image[t], ome=True, photometric="minisblack",
                             metadata={"axes": "ZYX", **fields})
    else:
        files = [source]
        axis = "TZYX" if slices > 1 else "TYX"
        tifffile.imwrite(source, image if slices > 1 else image[:, 0], ome=True,
                         photometric="minisblack", metadata={"axes": axis, **fields})
    original = [path.read_bytes() for path in files]
    model_calls = []

    def evaluate(frame, do_3D=False, z_axis=None, channel_axis=None):
        decoded = np.squeeze(frame, axis=channel_axis)
        expected_frame = image[len(model_calls)] if do_3D else image[len(model_calls), 0]
        np.testing.assert_array_equal(decoded, expected_frame)
        assert decoded.dtype == image.dtype
        model_calls.append(decoded.shape)
        return ((decoded > 0).astype(np.uint16),)

    args = {"batch_size": 3 if directory else 5, "batch_overlap": 1,
            "name_format": "{}.ome" if directory else "{}"}
    results = tmp_path / "results"
    method = "cellpose2D" if slices == 1 else "cellpose3D"
    tracking_args = {}
    if None in expected[1:]:
        tracking_args.update(distance_th=7.5, distance_th_units="px")
    if slices > 1 and expected[0] is None:
        tracking_args.update(z_th=2, z_th_units="planes")
    with patch.object(input_tools, "extract_tiff_calibration",
                      wraps=input_tools.extract_tiff_calibration) as extract:
        obj = cellSegTrack(source, str(results), calibration=manual, batch_args=args,
                           segmentation_args={"method": method, "model": SimpleNamespace(eval=evaluate)},
                           plot_args={"wheel_motor": "regular"}, tracking_args=tracking_args)
        assert obj.calibration["voxel_size_um"] == expected
        obj.run()
        assert len(model_calls) == 5
        for t, index in enumerate(obj.source_indices):
            np.testing.assert_array_equal(np.load(results / f"{index}.npy"), image[t] > 0)
        if directory:
            obj.set_batch(batch_number=1)
        obj.plot(update_labels=False, block_plot=False)
        try:
            if directory:
                assert obj.PACP.timetxt.get_text().startswith("TIME = 70 s")
                obj.PACP.batch_scroll(-1)
                obj.PACP.batch_scroll(1)
            obj._time_slider.set_val(5)
            assert obj.PACP.tg == 4
            assert obj.PACP.timetxt.get_text().startswith(last_clock)
            cell = obj.jitcells[0]
            assert list(cell.centers[-1]) == [0, 7, 3]
            obj.apoptosis([[int(cell.label), 0, obj.PACP.tg]])
            obj.update_labels(backup=False)
            obj.load(batch_args={"batch_size": 4, "batch_overlap": 2} if directory else None)
            assert [list(event) for event in obj.apoptotic_events] == [[0, 4]]
            assert obj.calibration["voxel_size_um"] == expected
            assert extract.call_count == len(files)
        finally:
            plt.close("all")
    assert [path.read_bytes() for path in files] == original


def test_tracking_distances_associate_each_coordinate_with_its_axis():
    args = tracking.fill_tracking_args({"method": "hungarian", "cost_attributes": ["distance"],
                                       "cost_ratios": [1.]})
    lateral_scale, _, z_th, z_scale = tracking.tracking_distances([1.5, .30, .20], args, 4)
    labels = [[0], [1, 2, 3, 4]]
    centers = [[[0, 0, 0]], [[0, 4, 0], [0, 0, 4], [1, 4, 0], [2, 4, 0]]]
    outline = np.array([[0, 0], [1, 0], [0, 1]])
    shapes = [[outline], [outline] * 4]
    with patch.object(tracking.Munkres, "compute", return_value=[(0, 0)]) as compute:
        tracking.hungarian_tracking(labels, centers, shapes, shapes, lateral_scale, z_th, args, z_scale=z_scale)
    np.testing.assert_allclose(compute.call_args.args[0], [[.8, 1.2, .8, 100.]])
    _, correspondence = tracking.greedy_tracking(
        [[0], [1, 2]], [centers[0], [centers[1][1], centers[1][0]]], lateral_scale, 1., z_th, z_scale=z_scale,
    )
    assert correspondence[1] == [[2, 0], [1, 1]]


def test_native_tracking_thresholds_have_explicit_units():
    args = tracking.fill_tracking_args({"method": "hungarian"})
    with pytest.raises(ValueError, match='requires X and Y.*distance_units="px"'):
        tracking.tracking_distances([None]*3, args, 2)
    with pytest.raises(ValueError, match='requires Z spacing.*z_th_units="planes"'):
        tracking.tracking_distances([None, .3, .2], args, 2)
    args.update(distance_units="px", z_th=3, z_th_units="planes")
    assert tracking.tracking_distances([None]*3, args, 2) == ((1., 1.), None, 3., 1.)


@pytest.mark.parametrize("legacy", [False, True])
def test_saved_calibration_is_guarded_before_any_results_access(tmp_path, legacy):
    source = tmp_path / "movie.tif"
    tifffile.imwrite(source, np.ones((3, 6, 8), dtype=np.uint16), photometric="minisblack", metadata={"axes": "TYX"})
    results = tmp_path / "results"
    obj = cellSegTrack(source, str(results), calibration={"time_interval_s": 30})
    save_CT_info(obj.CT_info, obj.path_to_save)
    info = results / "info.json"
    payload = json.loads(info.read_bytes())
    assert payload["calibration"] == obj.calibration
    assert "voxel_size" not in payload and "time_step" not in payload
    if legacy:
        del payload["calibration"]
        payload.update(voxel_size=[1, 1, 1], time_step=1)
        info.write_text(json.dumps(payload))
    before = info.read_bytes()
    with patch.object(np, "load", side_effect=AssertionError("read raster")), \
            patch.object(np, "save", side_effect=AssertionError("wrote raster")):
        with pytest.raises(ValueError, match="obsolete calibration" if legacy else "timing .*differs"):
            cellSegTrack(source, str(results), calibration={"time_interval_s": 60})
    assert info.read_bytes() == before


@pytest.mark.parametrize("shape,voxel_size,error", [
    ((3, 1, 6, 8), [None, .25, .25], "known Z and equal X/Y"),
    ((3, 1, 6, 8), [1.50, .30, .20], "known Z and equal X/Y"),
    ((3, 1, 6, 8), [1.50, .25, .25], "cannot process this channel layout"),
    ((3, 1, 6, 1), [1.50, .25, .25], "would shift native Z planes"),
])
def test_isotropization_rejects_unsafe_sampling(shape, voxel_size, error):
    stack = np.arange(np.prod(shape)).reshape(shape)
    with pytest.raises(ValueError, match=error):
        isotropize_stackRGB(stack, voxel_size)
    np.testing.assert_array_equal(stack.ravel(), np.arange(stack.size))


@pytest.mark.parametrize("slices, voxel_size", [
    (2, [1.50, .30, .20]),
    (2, [1.50, .30, None]),
    (2, [1.50, None, .20]),
    (2, [None, .30, .20]),
    (2, [None, None, None]),
    (1, [1.50, .30, .20]),
    (1, [None, .30, .20]),
])
def test_split_keeps_representable_spacing(tmp_path, slices, voxel_size):
    source = tmp_path / "source.ome.tif"
    image = np.arange(2*slices*6*8, dtype=np.uint16).reshape(2, slices, 6, 8)
    fields = {}
    for axis, size in zip("ZYX", voxel_size):
        if size is not None:
            fields[f"PhysicalSize{axis}"] = size * 1000
            fields[f"PhysicalSize{axis}Unit"] = "nm"
    tifffile.imwrite(source, image, ome=True, photometric="minisblack",
                     metadata={"axes": "TZYX", **fields})
    before = source.read_bytes()
    separate_times_hyperstack(str(tmp_path) + "/", source.name)
    output = tmp_path / "source.ome" / "1.ome.tif"
    split, calibration = tif_reader_5D(output)
    np.testing.assert_array_equal(split, image[1:2, :, None])
    assert split.dtype == image.dtype
    expected = voxel_size if slices > 1 else [None, *voxel_size[1:]]
    assert calibration["voxel_size"] == expected
    with tifffile.TiffFile(output) as tif:
        pixels = ElementTree.fromstring(tif.ome_metadata).find(".//{*}Pixels")
        for axis, size in zip("ZYX", voxel_size):
            field = f"PhysicalSize{axis}"
            if size is None:
                assert field not in pixels.attrib and f"{field}Unit" not in pixels.attrib
            else:
                assert float(pixels.attrib[field]) == size
                assert pixels.attrib[f"{field}Unit"] == "µm"
        assert not any(channel.get("Name") for channel in pixels.findall("{*}Channel"))
    assert source.read_bytes() == before


def test_training_export_preserves_selected_channel(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    output = tmp_path / "training"
    image = np.arange(60, dtype=np.uint16).reshape(2, 5, 6) * 1000
    tifffile.imwrite(source / "movie.ome.tif", image, ome=True, photometric="minisblack",
                     metadata={"axes": "CYX", "PhysicalSizeY": .30, "PhysicalSizeX": .20})
    generate_set([str(source) + "/"], str(output) + "/", 1, channels=1)
    crop, calibration = tif_reader_5D(output / "t0_z0.tif")
    assert crop.dtype == image.dtype
    np.testing.assert_array_equal(crop[0, 0, 0], image[1])
    assert calibration["voxel_size"] == pytest.approx([None, .30, .20])
    assert calibration["time_interval_s"] is None


@pytest.mark.parametrize("slices,spacing,display_yx,channels,native_scale,display_scale,origin,units", [
    (3, (1, 1, 1), (8, 12), [0], (1, 1, 1, 1), (1, 1, 1, 1), (0, 0, 0, 0), "µm"),
    (32, (8, 1, 1), (8, 12), [0], (1, 8, 1, 1), (1, 8, 1, 1), (0, 0, 0, 0), "µm"),
    (3, (8, 2, 3), (4, 6), [0, 1], (1, 8, 2, 3), (1, 8, 4, 6), (0, 0, 1, 1.5), "µm"),
    (3, (8, 2, 3), (8, 4), [0], (1, 8, 2, 3), (1, 8, 2, 9), (0, 0, 0, 3), "µm"),
    (3, (8, 2, 3), (4, 4), [0, 1], (1, 8, 2, 3), (1, 8, 4, 9), (0, 0, 1, 3), "µm"),
    (3, (None, None, None), (8, 12), [0], (1, 1, 1, 1), (1, 1, 1, 1), (0, 0, 0, 0), "px"),
    (3, (None, 2, 3), (4, 4), [0], (1, 1, 1, 1), (1, 1, 2, 3), (0, 0, .5, 1), "px"),
    (3, (8, None, 3), (8, 12), [0], (1, 1, 1, 1), (1, 1, 1, 1), (0, 0, 0, 0), "px"),
    (1, (None, 2, 3), (4, 4), [0], (1, 1, 2, 3), (1, 1, 4, 9), (0, 0, 1, 3), "µm"),
])
def test_correction_viewer_aligns_native_masks_and_display_images(
    monkeypatch, slices, spacing, display_yx, channels, native_scale, display_scale, origin, units
):
    from qlivecell.celltrack.core.plot.plotting import check_stacks_for_plotting
    from qlivecell.celltrack.core.tools.cell_tools import extract_jitcells_from_label_stack

    napari = pytest.importorskip("napari")
    viewer = napari.components.ViewerModel(ndisplay=3)
    monkeypatch.setattr(napari, "Viewer", lambda **kwargs: viewer)
    monkeypatch.setattr(napari, "current_viewer", lambda: viewer)
    z = min(slices - 1, 1)
    labels = np.zeros((2, slices, 8, 12), dtype=np.uint16)
    labels[:, z, 2:6, 3:9] = 1
    cells = extract_jitcells_from_label_stack(labels)
    stack = np.stack((labels * 210, labels * 127), axis=2)
    plot_args = {"channels": channels, "plot_stack_dims": display_yx,
                 "labels_colors": [(1., 0., 0.)]}
    plot_stack = check_stacks_for_plotting(None, stack, plot_args, 2, slices)
    panel = PA.PlotActionCT.__new__(PA.PlotActionCT)
    panel._native_yx = (8, 12)
    panel._plot_stack = plot_stack
    panel.calibration = {"voxel_size_um": spacing}
    panel.CTplot_masks = True
    panel.CTplot_args = plot_args
    panel.CTblocked_cells = []
    panel.jitcells_selected = cells
    panel.viewer3D()

    images = panel._napari_image_layers
    masks = panel._napari_mask_layers
    assert len(images) == (3 if len(channels) > 1 else 1)
    assert viewer.dims.axis_labels == (
        "frame", "Z (µm)" if slices > 1 and units == "µm" else "plane",
        f"Y ({units})", f"X ({units})",
    )
    for layer in images:
        assert layer.ndim == 4 and np.shares_memory(layer.data, plot_stack)
        np.testing.assert_allclose(layer.scale, display_scale)
        np.testing.assert_allclose(layer.translate, origin)
    for layer in masks:
        assert layer.ndim == 4 and layer.data.shape == labels.shape
        np.testing.assert_allclose(layer.scale, native_scale)
        np.testing.assert_allclose(layer.translate, 0)
    np.testing.assert_array_equal(masks[0].data > 0, labels > 0)
    # Independently derive the physical edges and a shared interior point.
    for layer in (images[0], masks[0]):
        lower = layer.data_to_world((-0.5,) * 4)
        upper = layer.data_to_world(np.asarray(layer.data.shape) - 0.5)
        np.testing.assert_allclose(lower, -0.5 * np.asarray(native_scale))
        np.testing.assert_allclose(upper, (np.asarray(labels.shape) - 0.5) * native_scale)
    point = tuple(np.array((0, z, 3, 5)) * native_scale)
    assert masks[0].data[0, z, 3, 5] == 255
    display_index = tuple(np.rint(images[0].world_to_data(point)).astype(int))
    assert images[0].data[display_index] > 170
    assert np.shares_memory(masks[0].data, panel._napari_masks_stack)

    panel.CTplot_masks = False
    panel._pre_labs_z_to_plot = []
    panel._napari_masks_dirty = True
    panel.update_3Dviewer3D()
    assert not masks[0].data.any()

    panel.CTplot_masks = True
    panel._plot_stack = plot_stack[:1]
    panel.jitcells_selected = extract_jitcells_from_label_stack(labels[:1])
    panel.update_3Dviewer3D(update_plot_stacks=True)
    for layer in images:
        assert layer.data.shape == (1, slices, *display_yx)
        np.testing.assert_allclose(layer.scale, display_scale)
        np.testing.assert_allclose(layer.translate, origin)
    np.testing.assert_array_equal(masks[0].data > 0, labels[:1] > 0)
    np.testing.assert_allclose(masks[0].scale, native_scale)
    viewer.layers.clear()


@pytest.mark.parametrize("slices,voxel_size,scale,labels", [
    (3, [1.50, .30, .20], (1, 1.5, .30, .20), ("frame", "Z (µm)", "Y (µm)", "X (µm)")),
    (1, [None, .30, .20], (1, 1, .30, .20), ("frame", "plane", "Y (µm)", "X (µm)")),
    (3, [None, .30, .20], (1, 1, 1, 1), ("frame", "plane", "Y (px)", "X (px)")),
])
def test_lineage_viewer_uses_zyx_scale_with_a_native_fallback(slices, voxel_size, scale, labels):
    data = np.zeros((1, slices, 1, 8, 12))
    colors = SimpleNamespace(get_map=lambda: ([], []), get_control=lambda label: 0)
    cell = SimpleNamespace(label=1, times=[0], centers=[[0, 4, 3]])
    tracker = SimpleNamespace(calibration={"voxel_size_um": voxel_size}, slices=slices,
                              hyperstack=data, jitcells=[cell], mitotic_events=[],
                              _plot_args={"labels_colors": colors, "channels": [0]})
    layers = []
    viewer = SimpleNamespace(dims=SimpleNamespace(),
                             window=SimpleNamespace(add_plugin_dock_widget=lambda **k: (None, None)))

    def add_layer(data, **kwargs):
        layers.append((data, kwargs["scale"]))

    viewer.add_image = viewer.add_tracks = viewer.add_points = add_layer
    napari = SimpleNamespace(Viewer=lambda **kwargs: viewer)
    utils = SimpleNamespace(Colormap=lambda **kwargs: None)
    with patch.dict(sys.modules, {"napari": napari, "napari.utils": utils}),             patch.object(napari_tools, "qt_platform", nullcontext):
        napari_tools.arboretum_napari(tracker)
    assert [values for _, values in layers] == [scale] * 3
    np.testing.assert_array_equal(layers[2][0], [[0, 0, 3, 4]])
    assert viewer.dims.axis_labels == labels
