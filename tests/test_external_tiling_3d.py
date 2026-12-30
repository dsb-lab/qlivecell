"""Public and numerical checks for the direct-volume tiling through the shared production candidate."""

from io import BytesIO
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scipy import ndimage as ndi

from qlivecell import cellSegTrack
from qlivecell.celltrack import celltrack as workflow
from qlivecell.celltrack.core.segmentation import segmentation as adapters
from qlivecell.celltrack.core.segmentation.preprocessing import check_preprocessing_args
from qlivecell.celltrack.core.segmentation.external_tiling import _active_tiling_args, _check_tiling_args
from qlivecell.celltrack.core.segmentation.tiling import _iter_fixed_tiles
from qlivecell.celltrack.core.tools.cell_tools import _native_source_raster
from qlivecell.celltrack.core.tools.ct_tools import compute_labels_stack
from test_segmentation_workflow import acquisition, cell_bytes, result_bytes


def volume_model(image, *, threshold, calls=None, tiling_args=None):
    if calls is not None:
        calls.append(image.copy())
    if tiling_args is not None:
        assert tiling_args == "custom backend keyword"
    result = ndi.label(image[:, 0] > threshold)[0].astype(np.uint32) * 29
    image.fill(0)
    return result


def plane_model(image, *, threshold):
    return ndi.label(image[0] > threshold)[0]


def tile_options(core=(2, 11, 12), halo=(1, 5, 6)):
    return dict(core_shape=core, halo=halo, overlap_threshold=.35, min_intersection=8, ambiguity_margin=.08)


def source_options(batch):
    return dict(batch_args=batch, analysis_channel=2, calibration={"voxel_size_um": (1.8, .6, .9)},
                tracking_args={"method": "hungarian", "distance_units": "px", "z_th_units": "planes"})


def preprocessing_for(pipeline):
    if pipeline == "native":
        return []
    return [
        dict(method="background_subtraction", scope="volume", target_channels=[2],
             source_channels=[3], percentile=25, times=[0, 1]),
        dict(method="spatial_resampling", scope="volume", target_spacing_um=(1.15, .42, .71)),
    ]


@pytest.mark.parametrize("layout", ["dictionary", "singleton", "combined"])
@pytest.mark.parametrize("grid", ["xy", "zyx"])
@pytest.mark.parametrize("pipeline", ["native", "physical-temporal"])
def test_public_native_geometry_tracking_and_mixed_sources(tmp_path, layout, grid, pipeline):
    source, files, indices, batch, images = acquisition(tmp_path, directory=True, times=2, slices=3)
    protected = {file: file.read_bytes() for file in files}
    outputs = {}
    observed = {}
    shape = (images.shape[1], *images.shape[-2:])
    working_shape = shape if pipeline == "native" else (5, 36, 49)
    core = (working_shape[0] if grid == "xy" else 2, 11, 12)
    halo = (0 if grid == "xy" else 1, 5, 6)
    plane_tiling = dict(core_shape=(15, 17), halo=(6, 8), overlap_threshold=.30,
                        min_intersection=4, ambiguity_margin=.05)
    for enabled in (False, True):
        volume_calls = []
        plane_calls = []
        settings = dict(method="custom3D", model=volume_model, input_channels=[2, 0, 2],
                        threshold=850, calls=volume_calls, compute_center_method="centroid")
        tiling = tile_options(core, halo) if enabled else None
        operations = preprocessing_for(pipeline)
        if layout == "dictionary":
            options = dict(segmentation_args=settings, preprocessing_args=operations, tiling_args=tiling)
        else:
            sources = [dict(settings, name="volume", preprocessing_args=operations, tiling_args=tiling)]
            if layout == "combined":
                def detect_plane(img, *, threshold):
                    plane_calls.append(img.shape)
                    return plane_model(img, threshold=threshold)

                sources.append(dict(name="plane", method="custom2D", model=detect_plane,
                                    input_channels=[2], threshold=850, compute_center_method="centroid",
                                    tiling_args=plane_tiling if enabled else None,
                                    concatenation3D_args=dict(centroid_method="geometric",
                                                               correction_method=None)))
                steps = [dict(method="complementary", inputs=["volume", "plane"], output="parent",
                              overlap_threshold=.5),
                         dict(method="consensus", mode="reference", inputs=["parent", "plane"],
                              output="final", overlap_threshold=.5, min_agreement=2)]
                options = dict(segmentation_args=sources, combined_segmentation_args=steps)
            else:
                options = dict(segmentation_args=sources)

        destination = tmp_path / f"result-{enabled}"
        experiment = cellSegTrack(source, str(destination), **source_options(batch), **options)
        if pipeline != "native":
            checked = (experiment._combined_sources["volume"]["operations"] if layout == "combined"
                       else experiment._preprocessing_args)
            assert checked[-1]["shape"] == working_shape
            np.testing.assert_allclose(checked[-1]["voxel_size_um"],
                                       np.array((1.8, .6, .9)) * np.array(shape) / working_shape)
        with (patch.object(workflow, "concatenate_to_3D", wraps=workflow.concatenate_to_3D) as link,
              patch.object(adapters, "resample_image", wraps=adapters.resample_image) as resample,
              patch.object(adapters, "restore_native_labels", wraps=adapters.restore_native_labels) as restore):
            experiment.segment()
        assert link.call_count == (len(indices) if layout == "combined" else 0)
        assert resample.call_count == restore.call_count == (0 if pipeline == "native" else len(indices))
        if layout == "combined":
            expected_planes = [(1, *shape[-2:])]
            if enabled:
                expected_planes = [(1, *(axis.stop - axis.start for axis in read))
                                   for read, _, _ in _iter_fixed_tiles(
                                       shape[-2:], plane_tiling["core_shape"], plane_tiling["halo"])]
            assert plane_calls == expected_planes * (len(indices) * shape[0])
        segmented = result_bytes(destination)
        experiment.track()
        reopened = cellSegTrack(source, str(destination), **source_options(batch))
        reopened.load()
        assert reopened._seg_args["model"] is None
        rebuilt = compute_labels_stack(np.zeros((len(indices), *shape), np.uint16), reopened.jitcells)
        for t, index in enumerate(indices):
            raster = np.load(destination / f"{index}.npy")
            np.testing.assert_array_equal(raster, rebuilt[t])
            assert raster.shape == shape and np.count_nonzero(np.unique(raster)) == 2
        tracked = result_bytes(destination)
        for saved in (segmented, tracked):
            metadata = json.loads(saved["metadata.json"])
            parameters = metadata["args"]
            if enabled:
                if layout == "combined":
                    assert parameters.pop("source_tiling_args") == json.loads(json.dumps(
                        dict(volume=tiling, plane=plane_tiling)))
                else:
                    assert parameters.pop("tiling_args") == json.loads(json.dumps(tiling))
            else:
                assert "tiling_args" not in parameters and "source_tiling_args" not in parameters
            saved["metadata.json"] = metadata
        outputs[enabled] = (segmented, tracked, cell_bytes(reopened))
        observed[enabled] = volume_calls

    before, tracked_before, cells_before = outputs[False]
    after, tracked_after, cells_after = outputs[True]
    assert before.keys() == after.keys()
    for name in before:
        if name.endswith(".npy") and layout != "combined":
            whole = np.load(BytesIO(before[name]))
            tiled = np.load(BytesIO(after[name]))
            # A whole direct prediction preserves its original IDs. Tiling compacts its tile-local IDs.
            np.testing.assert_array_equal(np.unique(whole), [0, 29, 58])
            np.testing.assert_array_equal(np.unique(tiled), [0, 1, 2])
            np.testing.assert_array_equal(tiled, whole // 29, strict=True)
        else:
            assert before[name] == after[name]
    assert tracked_before == tracked_after and cells_before == cells_after
    assert protected == {file: file.read_bytes() for file in files}
    assert observed[False][0].shape == (working_shape[0], 3, *working_shape[1:])
    assert len(observed[False]) == len(indices)
    expected_tiles = []
    for z in range(0, working_shape[0], core[0]):
        for y in range(0, working_shape[1], core[1]):
            for x in range(0, working_shape[2], core[2]):
                read = tuple(slice(max(0, start - h), min(length, start + size + h))
                             for start, h, length, size in zip((z, y, x), halo, working_shape, core))
                expected_tiles.append(observed[False][0][read[0], :, read[1], read[2]])
    assert len(observed[True]) == len(expected_tiles) * len(indices)
    for actual, expected in zip(observed[True], expected_tiles):
        np.testing.assert_array_equal(actual, expected, strict=True)
        np.testing.assert_array_equal(actual[:, 0], actual[:, 2])


@pytest.mark.parametrize("dispatch", ["dictionary", "singleton"])
def test_single_cover_keeps_volume_path_and_existing_custom_keyword(tmp_path, dispatch):
    source, _, _, batch, _ = acquisition(tmp_path, times=1, slices=3)
    outcomes = []
    for tiling in (None, tile_options((99, 99, 99), (80, 80, 80))):
        calls = []
        args = dict(method="custom3D", model=volume_model, input_channels=[2], threshold=850, calls=calls)
        operations = [dict(method="spatial_resampling", scope="volume", scale=(1.3, 1.2, 1.1))]
        if dispatch == "dictionary":
            args["tiling_args"] = "custom backend keyword"
            options = dict(segmentation_args=args, tiling_args=tiling, preprocessing_args=operations)
        else:
            options = dict(segmentation_args=[dict(args, name="one", tiling_args=tiling,
                                                  preprocessing_args=operations)])
        destination = tmp_path / str(len(outcomes))
        experiment = cellSegTrack(source, str(destination), **source_options(batch), **options)
        with patch.object(adapters, "_tile_records", side_effect=AssertionError("single tile must bypass")):
            experiment.segment()
        assert len(calls) == 1
        outcomes.append((result_bytes(destination), cell_bytes(experiment), calls[0]))
    assert outcomes[0][:2] == outcomes[1][:2]
    np.testing.assert_array_equal(outcomes[0][2], outcomes[1][2], strict=True)


@pytest.mark.parametrize("depth", [1, 2, 43])
def test_shallow_and_deep_custom_stacks_preserve_foreground_holes_and_ids(depth):
    shape = (depth, 15, 23)
    image = np.zeros((depth, 1, *shape[1:]), dtype=np.uint16)
    image[:, 0, 2:10, 4:18] = 900
    image[:, 0, 5:7, 9:11] = 0
    image[:, 0, 4:5, 17:21] = 900
    image[:, 0, 12:14, 16:19] = 500
    before = image.copy()

    def predict(stack):
        return np.select([stack[:, 0] == 900, stack[:, 0] == 500],
                         [np.uint64(2**63 + 4), np.uint64(2**63 + 70)],
                         default=np.uint64(0))

    args = dict(method="custom3D", model=predict)
    cfg = tile_options((3, 7, 8), (2, 4, 5))
    _, masks, labels = adapters.cell_segmentation3D(image, args, {}, tiling_args=cfg)
    stitched = _native_source_raster(shape, masks, labels)
    expected = np.select([image[:, 0] == 900, image[:, 0] == 500], [1, 2], default=0)
    np.testing.assert_array_equal(stitched, expected)
    np.testing.assert_array_equal(image, before)
    assert np.all(stitched[:, 5:7, 9:11] == 0)


def test_missing_foreground_and_within_tile_merge_are_preserved():
    shape = (5, 8, 24)
    stack = np.ones((5, 1, 8, 24), np.uint8)
    settings = tile_options((5, 8, 8), (0, 0, 2))
    predictions = []
    for index, (window, _, _) in enumerate(_iter_fixed_tiles(
        shape, settings["core_shape"], settings["halo"],
    )):
        padding = window[-1].stop - window[-1].start
        labels = np.zeros((5, 8, padding), np.uint16)
        labels[:, 1:3] = 7
        labels[:, 4:6] = 9
        if index == 1:
            labels[labels == 9] = 7
            labels[:, 1:3, 5:7] = 0
        predictions.append(labels)
    reads = iter(predictions)
    args = dict(method="custom3D", model=lambda tile: next(reads))
    _, masks, labels = adapters.cell_segmentation3D(stack, args, {}, tiling_args=settings)
    result = _native_source_raster(shape, masks, labels)
    assert np.all(result[:, 1:3, 11:13] == 0)
    assert np.all(result[:, 1:3, 0:8] > 0) and np.all(result[:, 1:3, 16:] > 0)
    assert result[2, 1, 9] == result[2, 4, 9] > 0
    assert np.all(result[:, 3:4] == 0)


@pytest.mark.parametrize("pipeline", ["native", "resampled"])
def test_cellpose_3d_keeps_channel_axes_and_size_policy(pipeline):
    image = np.full((4, 2, 8, 20), 80, dtype=np.uint16)
    calls = []

    def evaluate(frame, min_size=3, normalize=True, tile_overlap=.2, channel_axis=None,
                 z_axis=None, do_3D=False, anisotropy=1., channels=None):
        calls.append((frame.shape, min_size, normalize, tile_overlap, channel_axis, z_axis, do_3D, anisotropy))
        frame.fill(0)
        return np.ones((frame.shape[0], *frame.shape[-2:]), dtype=np.uint16), {}

    args, method_args = adapters.fill_segmentation_args(dict(
        method="cellpose3D", model=SimpleNamespace(eval=evaluate),
        min_size=5, normalize=False, tile_overlap=.25, anisotropy=2.4))
    operations = [] if pipeline == "native" else [dict(method="spatial_resampling", scope="volume", scale=(1.5, 1.5, 1.2))]
    resolved = check_preprocessing_args(operations, spatial_shape=(4, 8, 20))
    with patch.object(adapters, "restore_native_labels", wraps=adapters.restore_native_labels) as restore:
        _, masks, labels = adapters.cell_segmentation3D(
            image, args, method_args, preprocessing_args=resolved,
            tiling_args=tile_options((2, 20, 10), (1, 0, 5)),
        )
    for call in calls:
        assert call[0][1] == 2
        assert call[1:] == (-1, {"normalize": False}, .25, 1, 0, True, 2.4)
    assert len(calls) == (4 if pipeline == "native" else 9)
    assert restore.call_count == int(pipeline == "resampled")
    if pipeline == "resampled":
        assert restore.call_args.kwargs["min_size"] == 5
    assert labels == [[0]] * 4 and all(len(m[0]) == 160 for m in masks)
    assert np.all(image == 80)


@pytest.mark.parametrize("shape, core", [
    ((5, 8, 12), (2, 8, 12)), ((4, 5, 12), (4, 2, 12)), ((4, 8, 5), (4, 8, 2)),
])
def test_undersized_cellpose_read_is_rejected_before_backend(shape, core):
    image = np.ones((shape[0], 1, *shape[1:]), dtype=np.uint16)
    args = dict(method="cellpose3D", model=SimpleNamespace(eval=lambda image: None))
    with (patch.object(adapters, "_predict_3D_volume") as infer,
          pytest.raises(ValueError, match="two samples.*every read")):
        adapters.cell_segmentation3D(image, args, {}, tiling_args=tile_options(core, (0, 0, 0)))
    infer.assert_not_called()


@pytest.mark.parametrize("value", [
    {}, [], dict(tile_options(), padding=3), dict(tile_options(), core_shape=(2, 4)),
    dict(tile_options(), core_shape=(0, 2, 4)), dict(tile_options(), halo=(0, 0, -1)),
    dict(tile_options(), halo=(0, 0, np.bool_(True))), dict(tile_options(), overlap_threshold=np.nan),
    dict(tile_options(), overlap_threshold=1.5), dict(tile_options(), overlap_threshold=False),
    dict(tile_options(), min_intersection=0), dict(tile_options(), min_intersection=1.5),
    dict(tile_options(), min_intersection=False), dict(tile_options(), ambiguity_margin=np.nan),
    dict(tile_options(), ambiguity_margin=1.1), dict(tile_options(), ambiguity_margin=True),
])
def test_invalid_arguments(value):
    with pytest.raises((ValueError, TypeError)):
        _check_tiling_args(value, "custom3D")


@pytest.mark.parametrize("method", [
    "stardist3D", "cellseg3D", "panseg3D", "microsam3D", "watershed3D", "cytonucs3D",
])
def test_unreviewed_external_volume_backends_are_rejected(method):
    with pytest.raises(ValueError, match="External tiling supports"):
        _check_tiling_args(tile_options(), method)


def test_named_source_rejects_top_level_tiling(tmp_path):
    with pytest.raises(ValueError, match="inside each named source"):
        cellSegTrack(tmp_path / "unused", str(tmp_path / "results"),
                     segmentation_args=[dict(name="volume", method="custom3D", model=volume_model)],
                     tiling_args=tile_options())


@pytest.mark.parametrize("control", ["bad shape", "negative", "float", "masked"])
def test_invalid_tile_arrays_raise_before_reconstruction(control):
    stack = np.full((3, 1, 6, 8), 500, dtype=np.uint16)

    def wrong(image):
        output = np.ones((image.shape[0], *image.shape[-2:]), dtype=np.int16)
        if control == "bad shape":
            return output[:, 1:]
        if control == "negative":
            output[0, 0, 0] = -1
        if control == "float":
            output = output.astype(float)
        if control == "masked":
            output = np.ma.array(output, mask=False)
        return output

    with (patch.object(adapters, "extract_plane_masks") as extract,
          pytest.raises((ValueError, TypeError))):
        adapters.cell_segmentation3D(stack, dict(method="custom3D", model=wrong), {},
                                     tiling_args=tile_options((2, 6, 4), (1, 0, 1)))
    extract.assert_not_called()
    assert np.all(stack == 500)


def test_plane_scope_resampling_keeps_depth_before_tiling_a_direct_volume():
    image = np.zeros((4, 1, 8, 12), dtype=np.uint16)
    image[:, 0, 2:6, 3:10] = 900
    seen = []

    def predict(stack):
        seen.append(stack.shape)
        return ndi.label(stack[:, 0] > 300)[0]

    settings = dict(method="custom3D", model=predict)
    operation = dict(method="spatial_resampling", scope="plane", scale=(1.5, 1.25))
    resolved = check_preprocessing_args([operation], spatial_shape=(4, 8, 12), segment3D=True)
    with patch.object(adapters, "restore_native_labels", wraps=adapters.restore_native_labels) as restore:
        _, masks, labels = adapters.cell_segmentation3D(
            image, settings, {}, preprocessing_args=resolved,
            tiling_args=tile_options((4, 12, 8), (0, 0, 4)),
        )
    assert seen == [(4, 1, 12, 12), (4, 1, 12, 11)]
    assert restore.call_count == 1
    assert restore.call_args.args[0].shape == (4, 12, 15)
    assert restore.call_args.args[1] == (4, 8, 12)
    assert _native_source_raster((4, 8, 12), masks, labels).shape == (4, 8, 12)


@pytest.mark.parametrize("pipeline", ["native", "resampled"])
@pytest.mark.parametrize("explicit", [False, True])
def test_cellpose_3d_cutoff_counts_complete_native_instances(pipeline, explicit):
    image = np.zeros((4, 2, 8, 20), np.uint16)
    image[1:3, 0, 2:4, 8:12] = 1000
    image[1:3, 0, 6:7, 2:3] = 1000
    reference = image.copy()
    seen = []

    def model(frame, min_size=16, **kwargs):
        raster = ndi.label(frame[:, 0] > 500)[0]
        ids, counts = np.unique(raster[raster > 0], return_counts=True)
        seen.append((min_size, sorted(counts.tolist())))
        if min_size > 0:
            raster[np.isin(raster, ids[counts < min_size])] = 0
        frame.fill(0)
        return raster, None, None

    args = dict(method="cellpose3D", model=SimpleNamespace(eval=model))
    method_args = {"min_size": 16} if explicit else {}
    native = (4, 8, 20)
    settings = tile_options((4, 8, 10), (0, 0, 1))
    if pipeline == "native":
        pipeline = []
    else:
        pipeline = [dict(method="spatial_resampling", scope="volume", scale=(1., 1., .75))]
        settings = tile_options((4, 8, 7), (0, 0, 1))
    pipeline = check_preprocessing_args(pipeline, spatial_shape=native, segment3D=True)
    _, masks, labels = adapters.cell_segmentation3D(
        image, args, method_args, tiling_args=settings, preprocessing_args=pipeline,
    )
    raster = _native_source_raster(native, masks, labels)
    expected = np.zeros(native, dtype=bool)
    expected[1:3, 2:4, 8:12] = True
    assert len(seen) == (3 if pipeline else 2)
    assert all(cutoff == -1 and max(sizes, default=0) < 16 for cutoff, sizes in seen)
    np.testing.assert_array_equal(raster > 0, expected)
    assert np.unique(raster[raster > 0]).size == 1
    np.testing.assert_array_equal(image, reference)


def test_cellpose_receives_private_zcyx_crops_and_full_native_reference():
    image = np.arange(4 * 3 * 8 * 12, dtype=np.uint16).reshape((4, 3, 8, 12))
    image_reference = image.copy()
    calls = []

    def backend(tile, **kwargs):
        calls.append(tile.copy())
        tile.fill(65535)
        return np.ones((tile.shape[0], *tile.shape[-2:]), np.uint16), None, None

    args = dict(method="cellpose3D", model=SimpleNamespace(eval=backend))
    adapter = adapters.cell_segmentation3D_cellpose
    with patch.object(adapters, "cell_segmentation3D_cellpose", wraps=adapter) as observed:
        adapters.cell_segmentation3D(image[:, [2, 1]], args, {}, reference=image,
                                     tiling_args=tile_options((2, 8, 6), (1, 0, 3)))
    assert len(calls) == observed.call_count == 4
    for call, actual, (read, _, _) in zip(observed.call_args_list, calls, _iter_fixed_tiles(
        (4, 8, 12), (2, 8, 6), (1, 0, 3),
    )):
        assert call.kwargs["reference"] is image
        assert not np.shares_memory(call.args[0], image)
        np.testing.assert_array_equal(actual, image_reference[:, [2, 1]][read[0], :, read[1], read[2]])
    np.testing.assert_array_equal(image, image_reference)


def test_covering_extents_use_achieved_z_and_keep_depth_for_plane_resampling():
    shape = (4, 8, 12)
    settings = tile_options(shape)
    volumetric = check_preprocessing_args(
        [dict(method="spatial_resampling", scope="volume", scale=(1.5, 1., 1.))],
        spatial_shape=shape, segment3D=True,
    )
    assert _active_tiling_args(settings, shape, volumetric) == settings
    lateral = check_preprocessing_args(
        [dict(method="spatial_resampling", scope="plane", scale=(.75, .75))],
        spatial_shape=shape, segment3D=True,
    )
    assert _active_tiling_args(settings, shape, lateral) is None
    depth_split = tile_options((3, 8, 12))
    assert _active_tiling_args(depth_split, shape, lateral) == depth_split
