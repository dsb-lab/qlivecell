"""Public and numerical checks for external plane-wise segmentation."""

import json

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import tifffile
from scipy import ndimage as ndi

from qlivecell import cellSegTrack
from qlivecell.celltrack import celltrack as workflow
from qlivecell.celltrack.core.segmentation import segmentation as adapters
from qlivecell.celltrack.core.segmentation.external_tiling import _check_tiling_args
from qlivecell.celltrack.core.segmentation.preprocessing import check_preprocessing_args
from qlivecell.celltrack.core.tools.ct_tools import compute_labels_stack
from test_segmentation_workflow import acquisition, cell_bytes, result_bytes


def custom_model(image, *, threshold, calls=None, tiling_args=None):
    if calls is not None:
        calls.append(image.copy())
    if tiling_args is not None:
        assert tiling_args == "custom backend keyword"
    raster = ndi.label(image[0] > threshold)[0].astype(np.uint32) * 29
    image.fill(0)
    return raster


def volume_model(image, *, threshold):
    return ndi.label(image[:, 0] > threshold)[0].astype(np.uint32)


def tile_settings(core_shape=(11, 10), halo=(6, 8)):
    return dict(core_shape=core_shape, halo=halo, overlap_threshold=.35,
                min_intersection=4, ambiguity_margin=.08)


def source_options(batch):
    return dict(batch_args=batch, analysis_channel=2, calibration={"voxel_size_um": (1.8, .6, .9)},
                tracking_args={"method": "hungarian", "distance_units": "px", "z_th_units": "planes"})


def preprocessing_for(pipeline):
    settings = []
    if pipeline == "temporal-spatial":
        settings.append(dict(method="background_subtraction", scope="plane", target_channels=[2],
                             source_channels=[3], percentile=25, times=[0, 1]))
    if pipeline == "volume-spatial":
        settings.append(dict(method="gaussian", scope="volume", sigma=.35, sigma_units="px"))
    if pipeline != "native":
        settings.append(dict(method="spatial_resampling", scope="plane", scale=(1.5, 1.4)))
    return settings


@pytest.mark.parametrize("layout", ["dictionary", "singleton", "combined"])
@pytest.mark.parametrize("pipeline", ["native", "spatial", "temporal-spatial", "volume-spatial"])
def test_same_native_results_and_tracking_for_supported_call_patterns(tmp_path, layout, pipeline):
    source, files, indices, batch, images = acquisition(tmp_path, directory=True, times=2, slices=3)
    protected = {file: file.read_bytes() for file in files}
    outputs = {}
    observed = {}
    native = images.shape[-2:]
    concat = dict(distance_th_units="um", distance_th=4., correction_method="valley", correction_passes=2)
    for enabled in (False, True):
        volume_calls = []
        calls = []
        options = dict(method="custom2D", model=custom_model, input_channels=[2, 0, 2],
                       threshold=850, calls=calls, compute_center_method="centroid")
        tiling = tile_settings() if enabled else None
        operations = preprocessing_for(pipeline)
        if layout == "dictionary":
            arguments = dict(segmentation_args=options, preprocessing_args=operations,
                             concatenation3D_args=concat, tiling_args=tiling)
        else:
            sources = [dict(options, name="plane", preprocessing_args=operations,
                            concatenation3D_args=concat, tiling_args=tiling)]
            if layout == "combined":
                def direct(img, *, threshold):
                    volume_calls.append(img.shape)
                    return volume_model(img, threshold=threshold)

                sources.append(dict(name="volume", method="custom3D", model=direct,
                                    input_channels=[2], threshold=850, compute_center_method="centroid"))
                combine = [dict(method="complementary", inputs=["plane", "volume"], output="parent",
                                overlap_threshold=.5),
                           dict(method="consensus", mode="reference", inputs=["parent", "volume"],
                                output="final", overlap_threshold=.5, min_agreement=2)]
                arguments = dict(segmentation_args=sources, combined_segmentation_args=combine)
            else:
                arguments = dict(segmentation_args=sources)

        destination = tmp_path / f"result-{enabled}"
        experiment = cellSegTrack(source, str(destination), **source_options(batch), **arguments)
        association = workflow.concatenate_to_3D
        restored = adapters.restore_native_labels
        with (patch.object(workflow, "concatenate_to_3D", wraps=association) as link,
              patch.object(adapters, "restore_native_labels", wraps=restored) as restore):
            experiment.segment()
        assert link.call_count == len(indices)
        assert restore.call_count == (0 if pipeline == "native" else len(indices) * images.shape[1])
        state = cell_bytes(experiment) if layout != "combined" else None
        segmentation = result_bytes(destination)
        experiment.track()
        reopened = cellSegTrack(source, str(destination), **source_options(batch))
        reopened.load()
        assert reopened._seg_args["model"] is None
        rebuilt = compute_labels_stack(np.zeros((len(indices), images.shape[1], *native), np.uint16),
                                       reopened.jitcells)
        for t, index in enumerate(indices):
            raster = np.load(destination / f"{index}.npy")
            np.testing.assert_array_equal(raster, rebuilt[t])
            assert raster.shape == (images.shape[1], *native)
            assert np.count_nonzero(np.unique(raster)) == 2
        if layout == "combined":
            assert volume_calls == [(3, 1, *native)] * 2
            assert {file.name for file in destination.glob("*.npy")} == {f"{i}.npy" for i in indices}
        # Compare all pre-tracking and tracked bytes except the approved provenance key.
        tracked = result_bytes(destination)
        for saved in (segmentation, tracked):
            metadata = json.loads(saved["metadata.json"])
            params = metadata["args"]
            if enabled:
                key = "source_tiling_args" if layout == "combined" else "tiling_args"
                expected = json.loads(json.dumps(tiling))
                if layout == "combined":
                    expected = {"plane": expected}
                assert params.pop(key) == expected
            else:
                assert "tiling_args" not in params and "source_tiling_args" not in params
            saved["metadata.json"] = metadata
        outputs[enabled] = (segmentation, state, tracked)
        observed[enabled] = calls

    assert outputs[False] == outputs[True]
    working = observed[False][0]
    assert working.shape[-2:] == (native if pipeline == "native" else (38, 55))
    assert len(observed[False]) == len(indices) * images.shape[1]
    core_y, core_x = (11, 10)
    windows = []
    height, width = working.shape[-2:]
    for y in range(0, height, core_y):
        for x in range(0, width, core_x):
            patch_y = slice(max(0, y - 6), min(height, y + core_y + 6))
            patch_x = slice(max(0, x - 8), min(width, x + core_x + 8))
            windows.append(working[:, patch_y, patch_x])
    assert len(observed[True]) == len(observed[False]) * len(windows)
    for observed_tile, expected_tile in zip(observed[True], windows):
        np.testing.assert_array_equal(observed_tile, expected_tile, strict=True)
        np.testing.assert_array_equal(observed_tile[0], observed_tile[2])
    assert protected == {file: file.read_bytes() for file in files}


@pytest.mark.parametrize("dispatch", ["dictionary", "singleton"])
def test_single_working_grid_tile_is_the_untiled_path(tmp_path, dispatch):
    source, _, _, batch, _ = acquisition(tmp_path, times=1, slices=2)
    outputs = []
    for tiling in (None, tile_settings((100, 100), (90, 90))):
        calls = []
        args = dict(method="custom2D", model=custom_model, input_channels=[2], threshold=850, calls=calls)
        operations = preprocessing_for("spatial")
        if dispatch == "dictionary":
            options = dict(segmentation_args=args, tiling_args=tiling, preprocessing_args=operations)
        else:
            options = dict(segmentation_args=[dict(args, name="one", tiling_args=tiling,
                                                  preprocessing_args=operations)])
        destination = tmp_path / str(len(outputs))
        experiment = cellSegTrack(source, str(destination), **source_options(batch), **options)
        with patch.object(adapters, "_tile_records", side_effect=AssertionError("single tile must bypass")):
            experiment.segment()
        assert len(calls) == 2
        outputs.append((result_bytes(destination), cell_bytes(experiment), calls))
    assert outputs[0][:2] == outputs[1][:2]
    for a, b in zip(outputs[0][2], outputs[1][2]):
        np.testing.assert_array_equal(a, b, strict=True)


def test_dictionary_keeps_an_existing_custom_keyword_named_tiling_args(tmp_path):
    source, _, _, batch, _ = acquisition(tmp_path, times=1, slices=2)
    experiment = cellSegTrack(source, str(tmp_path / "output"), **source_options(batch),
                              segmentation_args=dict(method="custom2D", model=custom_model,
                                                     input_channels=[2], threshold=850,
                                                     tiling_args="custom backend keyword"))
    experiment.segment()
    assert experiment._seg_method_args["tiling_args"] == "custom backend keyword"


@pytest.mark.parametrize("channels", [1, 2])
def test_stardist_keeps_layout_and_native_tile_options(channels):
    stack = np.full((1, channels, 9, 15), 200, dtype=np.uint16)
    seen = []

    def predict(img, axes=None, n_tiles=None, prob_thresh=None):
        seen.append((img.ndim, axes, n_tiles, prob_thresh))
        return np.ones(img.shape[-2:], dtype=np.uint16), {}

    tiles = (2, 2) if channels == 1 else (1, 2, 2)
    args = dict(method="stardist2D", model=SimpleNamespace(
        predict_instances=predict, config=SimpleNamespace(n_channel_in=channels)))
    masks = adapters.cell_segmentation3D(
        stack, args, dict(n_tiles=tiles, prob_thresh=.2),
        tiling_args=tile_settings((9, 6), (0, 3)),
    )[1]
    assert seen == [(2, "YX", tiles, .2) if channels == 1 else (3, "CYX", tiles, .2)] * 3
    assert len(masks[0]) == 1 and len(masks[0][0]) == 9 * 15


@pytest.mark.parametrize("scale", [None, (1.5, 1.2)])
def test_cellpose_size_and_normalization_forwarding_and_native_reconstruction(scale):
    image = np.full((1, 2, 8, 20), 80, dtype=np.uint16)
    seen = []

    def evaluate(frame, min_size=3, normalize=True, tile_overlap=.2, channel_axis=None):
        seen.append((frame.shape, min_size, normalize, tile_overlap, channel_axis))
        return np.ones(frame.shape[-2:], dtype=np.uint16), {}

    args, method_args = adapters.fill_segmentation_args(dict(
        method="cellpose2D", model=SimpleNamespace(eval=evaluate),
        min_size=5, normalize=False, tile_overlap=.25))
    options = [] if scale is None else [dict(method="spatial_resampling", scope="plane", scale=scale)]
    resolved = check_preprocessing_args(options, spatial_shape=(1, 8, 20))
    with patch.object(adapters, "restore_native_labels", wraps=adapters.restore_native_labels) as restore:
        _, masks, _ = adapters.cell_segmentation3D(
            image, args, method_args, preprocessing_args=resolved,
            tiling_args=tile_settings((20, 10), (0, 5)),
        )
    assert all(call[1:] == (-1, {"normalize": False}, .25, 0)
               for call in seen)
    assert len(seen) == (2 if scale is None else 3)
    assert all(call[0][0] == 2 for call in seen)
    assert restore.call_count == int(scale is not None)
    if scale is not None:
        assert restore.call_args.kwargs["min_size"] == 5
    assert len(masks[0]) == 1 and len(masks[0][0]) == 160
    assert np.all(image == 80)


@pytest.mark.parametrize("scale", [None, (.5, 1.)])
@pytest.mark.parametrize("explicit", [False, True])
def test_cellpose_defers_cutoff_until_stitching_and_native_grid(scale, explicit):
    image = np.zeros((1, 1, 8, 20), dtype=np.uint16)
    image[0, 0, 2:4, 8:12] = 1000
    image[0, 0, 6:8, 4:6] = 1000
    calls = []

    def model(frame, min_size=8, channel_axis=None):
        labels = ndi.label(frame[0] > 300)[0]
        ids, counts = np.unique(labels[labels > 0], return_counts=True)
        calls.append((min_size, sorted(counts.tolist())))
        if min_size > 0:
            labels[np.isin(labels, ids[counts < min_size])] = 0
        return labels, {}

    options = dict(method="cellpose2D", model=SimpleNamespace(eval=model))
    if explicit:
        options["min_size"] = 8
    args, kwargs = adapters.fill_segmentation_args(options)
    operations = [] if scale is None else [dict(method="spatial_resampling", scope="plane", scale=scale)]
    resolved = check_preprocessing_args(operations, spatial_shape=(1, 8, 20))
    tiling = dict(tile_settings((8, 10), (0, 1)), min_intersection=1)
    _, masks, _ = adapters.cell_segmentation3D(
        image, args, kwargs, preprocessing_args=resolved, tiling_args=tiling,
    )
    assert len(calls) == 2 and all(cutoff == -1 for cutoff, _ in calls)
    assert all(size < 8 for _, sizes in calls for size in sizes)
    assert len(masks[0]) == 1
    assert {tuple(site) for site in masks[0][0]} == {(x, y) for x in range(8, 12) for y in range(2, 4)}


@pytest.mark.parametrize("value", [
    {}, [], dict(tile_settings(), extra=3), dict(tile_settings(), core_shape=(0, 2)),
    dict(tile_settings(), core_shape=(1, 2, 3)), dict(tile_settings(), halo=(0, -1)),
    dict(tile_settings(), halo=(0, True)), dict(tile_settings(), overlap_threshold=np.nan),
    dict(tile_settings(), overlap_threshold=1.1), dict(tile_settings(), overlap_threshold=False),
    dict(tile_settings(), min_intersection=0), dict(tile_settings(), min_intersection=2.5),
    dict(tile_settings(), min_intersection=np.bool_(True)),
    dict(tile_settings(), min_intersection=np.timedelta64(4, "s")),
    dict(tile_settings(), core_shape=(np.timedelta64(8, "s"), 5)),
    dict(tile_settings(), halo=(np.timedelta64(0, "s"), 1)),
    dict(tile_settings(), ambiguity_margin=np.inf), dict(tile_settings(), ambiguity_margin=-.1),
    dict(tile_settings(), ambiguity_margin=1.1), dict(tile_settings(), ambiguity_margin=True),
    {key: value for key, value in tile_settings().items() if key != "ambiguity_margin"},
    {key: value for key, value in tile_settings().items() if key != "min_intersection"},
])
def test_malformed_tile_configuration(value):
    with pytest.raises((ValueError, TypeError)):
        _check_tiling_args(value, "custom2D")


def test_custom3d_rejects_yx_tiling_dimensions():
    with pytest.raises(ValueError, match="three positive ZYX integer lengths"):
        _check_tiling_args(tile_settings(), "custom3D")


@pytest.mark.parametrize("method", ["microsam2D", "instanseg2D", "omnipose2D", "sobel2D", None])
def test_unsupported_backends_are_explicit(method):
    with pytest.raises(ValueError, match="supports"):
        _check_tiling_args(tile_settings(), method)


def test_named_source_rejects_top_level_tiling(tmp_path):
    with pytest.raises(ValueError, match="inside each named source"):
        cellSegTrack(tmp_path / "unused", str(tmp_path / "results"),
                     segmentation_args=[dict(name="one", method="custom2D", model=custom_model)],
                     tiling_args=tile_settings())


@pytest.mark.parametrize("control", ["bad shape", "negative", "float", "masked"])
def test_invalid_tile_result_raises_before_extracting_native_geometry(control):
    stack = np.full((1, 1, 4, 8), 500, dtype=np.uint16)

    def wrong(image):
        output = np.ones(image.shape[-2:], dtype=np.int16)
        if control == "bad shape":
            return output[:, 1:]
        if control == "negative":
            output[0, 0] = -1
        if control == "float":
            output = output.astype(float)
        if control == "masked":
            output = np.ma.array(output, mask=False)
        return output

    with (patch.object(adapters, "extract_plane_masks") as extract,
          pytest.raises((ValueError, TypeError))):
        adapters.cell_segmentation3D(stack, dict(method="custom2D", model=wrong), {},
                                     tiling_args=tile_settings((4, 4), (0, 1)))
    extract.assert_not_called()
    assert np.all(stack == 500)


def test_normalized_values_use_plain_json_scalars():
    options = _check_tiling_args(dict(core_shape=np.array([5, 6]), halo=[np.int64(0), np.uint64(4)],
                                     overlap_threshold=np.float32(.5), min_intersection=np.int64(1),
                                     ambiguity_margin=np.float64(.25)), "cellpose2D")
    assert json.loads(json.dumps(options)) == dict(core_shape=[5, 6], halo=[0, 4],
                                                  overlap_threshold=.5, min_intersection=1,
                                                  ambiguity_margin=.25)


@pytest.mark.parametrize("method", ["cellpose2D", "stardist2D"])
def test_adapter_reference_is_full_native_plane_and_private_crop(method):
    image = np.arange(60, dtype=np.uint16).reshape((1, 1, 6, 10))
    original = image.copy()
    observed = []

    def predict(frame, **kwargs):
        observed.append(frame.copy())
        frame[:] = 0
        return np.ones(frame.shape[-2:], dtype=np.uint16), {}

    model = SimpleNamespace(eval=predict, predict_instances=predict)
    args = dict(method=method, model=model)
    function = f"cell_segmentation2D_{method[:-2]}"
    with patch.object(adapters, function, wraps=getattr(adapters, function)) as adapter:
        adapters.cell_segmentation3D(image, args, {}, tiling_args=tile_settings((6, 5), (0, 2)))
    assert adapter.call_count == 2
    for call in adapter.call_args_list:
        reference = call.kwargs["reference"]
        assert np.shares_memory(reference, image)
        assert reference.shape == (1, 6, 10)
        assert not np.shares_memory(call.args[0], image)
    for seen, expected in zip(observed, (original[0, :, :, :7], original[0, :, :, 3:])):
        np.testing.assert_array_equal(seen, expected[0] if method == "stardist2D" else expected)
    np.testing.assert_array_equal(image, original)


def test_reused_predictor_output_buffer_is_consumed_per_tile():
    image = np.zeros((1, 1, 6, 10), dtype=np.uint16)
    image[..., 2:4, 3:7] = 900
    output = np.empty((6, 7), np.uint16)

    def predict(frame):
        output[:] = frame[0] > 400
        return output

    _, masks, _ = adapters.cell_segmentation3D(
        image, dict(method="custom2D", model=predict), {},
        tiling_args=tile_settings((6, 5), (0, 2)),
    )
    assert len(masks[0]) == 1 and len(masks[0][0]) == 8
