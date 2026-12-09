import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.plot.plotting import check_stacks_for_plotting
from qlivecell.celltrack.core.segmentation.preprocessing import check_preprocessing_args
from qlivecell.celltrack.core.segmentation.segmentation import cell_segmentation3D
from qlivecell.celltrack.core.tools.save_tools import load_CT_info
from qlivecell.celltrack.core.tracking.tracking_tools import get_labels_centers
from test_cell_discontinuities import check_caches


@pytest.fixture
def channel_movie(tmp_path):
    source = tmp_path / "channels.ome.tif"
    images = np.empty((3, 2, 4, 8, 12), dtype=np.float32)
    y, x = np.indices(images.shape[-2:])
    for channel in range(4):
        images[:, :, channel] = 50 + 10 * channel + x + (channel + 1) * y
    images[:, 0, 1, 2, 2:4] = [9, 1]
    images[:, 1, 1, 2, 2:4] = [90, 10]
    images[:, 0, 3, 2, 2:4] = [10, 90]
    images[:, 1, 3, 2, 2:4] = [1, 9]
    tifffile.imwrite(source, images, ome=True, photometric="minisblack", metadata={"axes": "TZCYX"})
    return source, images


def test_model_analysis_and_display_channels_are_independent(tmp_path, channel_movie):
    source, images = channel_movie
    source_bytes = source.read_bytes()
    geometry = np.zeros(images.shape[-2:], dtype=np.uint16)
    geometry[2, 2:4] = 1
    all_inputs, centers = [], []
    for case, (selected, analysis, display) in enumerate((
        ([2, 0], 1, [0]), ([0, 2], 1, [3]), ([2, 0], 3, [0, 1, 2, 3])
    )):
        seen = []

        def infer(plane, **kwargs):
            t, z = divmod(len(seen), 2)
            np.testing.assert_array_equal(plane, images[t, z, selected])
            assert not np.shares_memory(plane, tracker.hyperstack)
            seen.append(plane.copy())
            plane.fill(0)
            return (geometry,)

        results = tmp_path / f"result-{case}"
        tracker = cellSegTrack(
            source, str(results), analysis_channel=analysis, plot_args={"channels": display},
            segmentation_args={"method": "cellpose2D", "model": SimpleNamespace(eval=infer),
                               "input_channels": selected},
            concatenation3D_args={"do_3Dconcatenation": False},
            tracking_args={"method": "hungarian", "distance_units": "px",
                           "cost_attributes": ["distance"], "cost_ratios": [1.],
                           "z_th": 0, "z_th_units": "planes"},
        )
        np.testing.assert_array_equal(tracker.hyperstack, images[:1])
        tracker.cell_segmentation()
        with patch("qlivecell.celltrack.celltrack.get_labels_centers", wraps=get_labels_centers) as measure:
            tracker.cell_tracking()
        for t, call in enumerate(measure.call_args_list):
            np.testing.assert_array_equal(call.args[0], images[t:t + 2, :, analysis])
        tracker.load(load_ct_info=False)
        np.testing.assert_array_equal(tracker.hyperstack, images)
        assert tracker._plot_args["channels"] == display
        assert np.load(results / "0.npy").shape == (2, 8, 12)
        np.testing.assert_array_equal(np.load(results / "0.npy") > 0, [geometry > 0] * 2)
        assert len(tracker.jitcells) == 2
        check_caches(tracker.jitcells, images[:, :, analysis], "weighted_centroid")
        centers.append(tracker.jitcells[1].centers[0].copy())
        all_inputs.append(seen)

    np.testing.assert_array_equal(all_inputs[0], all_inputs[2])
    np.testing.assert_array_equal(np.asarray(all_inputs[0])[:, ::-1], all_inputs[1])
    np.testing.assert_allclose(centers[0], centers[1])
    assert centers[0][1] == pytest.approx(2.1)
    assert centers[2][1] == pytest.approx(2.9)
    assert source.read_bytes() == source_bytes


@pytest.mark.parametrize("filtering", [
    [], [dict(method="gaussian", scope="plane", sigma=1, sigma_units="px")],
    [dict(method="median", scope="plane", radius=1, radius_units="px")],
])
def test_existing_plane_gate_uses_native_analysis_signal(filtering):
    native = np.zeros((1, 3, 8, 12), dtype=np.uint16)
    native[0, 1, 2, 2:4] = 100
    native[0, 2, 6, 8] = 100
    native[0, 0, 2, 2:4] = 100
    source = native[:, :1]
    raster = np.zeros((8, 12), dtype=np.uint16)
    raster[2, 2:4] = 1
    infer = Mock(return_value=(raster,))
    args = {"method": "cellpose2D", "model": SimpleNamespace(eval=infer)}
    operations = check_preprocessing_args(filtering)
    _, kept, _ = cell_segmentation3D(source, args, {}, reference=native, analysis_channel=1,
                                     preprocessing_args=operations)
    _, removed, _ = cell_segmentation3D(source, args, {}, reference=native, analysis_channel=2,
                                        preprocessing_args=operations)
    np.testing.assert_array_equal(kept[0][0], [[2, 2], [3, 2]])
    assert removed == [[]]
    np.testing.assert_array_equal(infer.call_args_list[0].args[0], infer.call_args_list[1].args[0])


@pytest.mark.parametrize("configured_model", [False, True])
def test_reopen_recovers_analysis_without_segmentation_channels(tmp_path, channel_movie, configured_model):
    source, images = channel_movie
    results = tmp_path / "results"
    raster = np.zeros((2, 8, 12), dtype=np.uint16)
    raster[:, 2, 2:4] = 1
    infer = Mock(return_value=(raster,))
    options = {"method": "cellpose3D", "model": SimpleNamespace(eval=infer)}
    original = cellSegTrack(source, str(results), analysis_channel=3,
                            segmentation_args=dict(options, input_channels=[2, 0]))
    original.cell_segmentation()
    info = results / "info.json"
    assert load_CT_info(original.path_to_save).args["seg_args"]["input_channels"] == [2, 0]
    saved = json.loads(info.read_text())
    del saved["args"]["seg_args"]["input_channels"]
    info.write_text(json.dumps(saved))

    reopened = cellSegTrack(source, str(results), segmentation_args=options if configured_model else None,
                            batch_args={"batch_size": 2, "batch_overlap": 1})
    reopened.load()
    assert reopened.analysis_channel == 3
    assert reopened._seg_args["input_channels"] is None
    assert reopened._plot_args["channels"] == [0, 1, 2, 3]
    reopened.set_batch(batch_number=1, plotting=False)
    times = reopened.batch_times_list_global
    np.testing.assert_array_equal(reopened.hyperstack, images[times])
    check_caches(reopened.jitcells, images[times, :, 3], "weighted_centroid")

    triangle = np.array([[6, 4], [8, 4], [6, 6]], dtype=np.uint16)
    reopened.append_cell_from_outlines_t([triangle], [0], 0)
    check_caches(reopened.jitcells, images[times, :, 3], "weighted_centroid")
    assert infer.call_count == len(images)

    before = [file.read_bytes() for file in sorted(results.glob("*.npy"))]
    with pytest.raises(ValueError, match="analysis_channel"):
        cellSegTrack(source, str(results), analysis_channel=1)
    assert before == [file.read_bytes() for file in sorted(results.glob("*.npy"))]


@pytest.mark.parametrize("selection", [[], [-1], [4], [True], [1.0], 1, [[1]]])
def test_rejects_invalid_source_selections(tmp_path, channel_movie, selection):
    source, _ = channel_movie
    model = SimpleNamespace(eval=Mock())
    with pytest.raises(ValueError, match="input_channels"):
        cellSegTrack(source, str(tmp_path / "results"), analysis_channel=1,
                     segmentation_args={"method": "cellpose3D", "model": model,
                                        "input_channels": selection})
    model.eval.assert_not_called()


def test_multichannel_input_roles_must_be_explicit_for_new_segmentation(tmp_path, channel_movie):
    source, _ = channel_movie
    results = tmp_path / "results"
    with pytest.raises(ValueError, match="analysis_channel"):
        cellSegTrack(source, str(results))
    with pytest.raises(ValueError, match="analysis_channel"):
        cellSegTrack(source, str(results), analysis_channel=True)
    with pytest.raises(ValueError, match="plot channels"):
        cellSegTrack(source, str(results), analysis_channel=1, plot_args={"channels": [4]})
    model = SimpleNamespace(eval=Mock())
    args = {"method": "cellpose3D", "model": model}
    with pytest.raises(ValueError, match="input_channels"):
        cellSegTrack(source, str(results), analysis_channel=1, segmentation_args=dict(args, channels=[0, 0]))
    tracker = cellSegTrack(source, str(results), analysis_channel=1, segmentation_args=args)
    with pytest.raises(ValueError, match="input_channels"):
        tracker.cell_segmentation()
    model.eval.assert_not_called()
    assert not list(results.glob("*.npy"))


def test_single_channel_defaults(tmp_path):
    source = tmp_path / "single.tif"
    image = np.full((8, 12), 21, dtype=np.uint16)
    tifffile.imwrite(source, image, photometric="minisblack")
    model = SimpleNamespace(eval=Mock(return_value=(np.ones_like(image),)))
    tracker = cellSegTrack(source, str(tmp_path / "results"),
                          segmentation_args={"method": "cellpose2D", "model": model})
    tracker.cell_segmentation()
    assert tracker.analysis_channel == 0
    assert tracker._plot_args["channels"] == [0]
    np.testing.assert_array_equal(model.eval.call_args.args[0], image[None])


@pytest.mark.parametrize("method,channels", [
    ("stardist2D", [2]), ("stardist2D", [2, 0]), ("stardist3D", [1]), ("stardist3D", [2, 2]),
])
def test_stardist_uses_configured_channel_count_and_axes(tmp_path, channel_movie, method, channels):
    source, images = channel_movie
    volume = method.endswith("3D")
    raster = np.zeros((2, 8, 12) if volume else (8, 12), dtype=np.uint16)
    infer = Mock(return_value=(raster, {}))
    model = SimpleNamespace(config=SimpleNamespace(n_channel_in=len(channels)), predict_instances=infer)
    args = {"method": method, "model": model, "input_channels": channels}
    tracker = cellSegTrack(source, str(tmp_path / "results"), analysis_channel=3, segmentation_args=args,
                          concatenation3D_args={"do_3Dconcatenation": False})
    tracker.cell_segmentation()
    for i, call in enumerate(infer.call_args_list):
        if volume:
            expected, axes = images[i][:, channels], "ZCYX"
        else:
            t, z = divmod(i, 2)
            expected = images[t, z, channels]
            axes = "CYX"
            if len(channels) == 1:
                expected, axes = expected[0], "YX"
        np.testing.assert_array_equal(call.args[0], expected)
        assert call.kwargs["axes"] == axes
    infer.reset_mock()
    model.config.n_channel_in += 1
    with pytest.raises(ValueError, match="StarDist model requires"):
        tracker.cell_segmentation()
    infer.assert_not_called()


@pytest.mark.parametrize("version,channel_count", [("3.1.1.2", 3), ("4.2.1.1", 4), ("2.2.3", 1)])
def test_cellpose_rejects_unsupported_model_inputs(version, channel_count):
    model = SimpleNamespace(nchan=2, eval=Mock())
    args = {"method": "cellpose3D", "model": model}
    with patch("qlivecell.celltrack.core.segmentation.segmentation.version", return_value=version):
        with pytest.raises(ValueError, match="Cellpose"):
            cell_segmentation3D(np.ones((2, channel_count, 8, 12)), args, {})
    model.eval.assert_not_called()


def test_display_uses_all_source_channels_by_default(tmp_path, channel_movie):
    source, images = channel_movie
    tracker = cellSegTrack(source, str(tmp_path / "results"), analysis_channel=1)
    assert tracker._plot_args["channels"] == [0, 1, 2, 3]
    args = tracker._plot_args.copy()
    rgb = check_stacks_for_plotting(None, images, args, 3, 2)
    single = dict(args, channels=[3])
    gray = check_stacks_for_plotting(None, images, single, 3, 2)
    assert rgb.shape == (3, 2, 8, 12, 3)
    assert gray[0, 0, 2, 3] > 0
    assert rgb[0, 0, 2, 3, 0] >= gray[0, 0, 2, 3]


@pytest.mark.parametrize("version,selected", [
    ("3.1.1.2", [2]), ("3.1.1.2", [2, 0]),
    ("4.2.1.1", [2]), ("4.2.1.1", [2, 0]), ("4.2.1.1", [2, 0, 3]),
])
def test_cellpose_input_count_axes_and_order(tmp_path, channel_movie, version, selected):
    source, images = channel_movie
    raster = np.zeros((2, 8, 12), dtype=np.uint16)
    infer = Mock(return_value=(raster,))
    model = SimpleNamespace(nchan=2, eval=infer)
    args = {"method": "cellpose3D", "model": model, "input_channels": selected}
    tracker = cellSegTrack(source, str(tmp_path / "results"), analysis_channel=1, segmentation_args=args)
    with patch("qlivecell.celltrack.core.segmentation.segmentation.version", return_value=version):
        tracker.cell_segmentation()
    kwargs = {"channel_axis": 1, "z_axis": 0, "do_3D": True}
    if version.startswith("3"):
        kwargs["channels"] = None
    assert infer.call_count == len(images)
    for t, call in enumerate(infer.call_args_list):
        np.testing.assert_array_equal(call.args[0], images[t][:, selected])
        assert call.kwargs == kwargs
