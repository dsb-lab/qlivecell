"""Public multi-source postprocessing and native-raster composition."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack, combine_segmentations, refine_segmentation_to_reference
from qlivecell.analysis import filter_instances, measure_instances, morph_instances, select_instance_ids
from qlivecell.celltrack import celltrack as workflow

from test_combined_segmentation_workflow import configurations, fixture_settings
from test_segmentation_workflow import result_bytes
from test_sequential_segmentation_workflow import acquisition, standalone
from test_single_source_postprocessing import check_cells, filter_raster, read_result


def independent_predictions(folder, source, options, sources, indices):
    rasters = {}
    for config in sources:
        args = dict(config)
        name = args.pop("name")
        args.pop("postprocessing_args", None)
        workflow_args = {}
        for key in ("preprocessing_args", "concatenation3D_args", "tiling_args"):
            workflow_args[key] = args.pop(key, None)
        output = folder / name
        cellSegTrack(source, str(output), segmentation_args=args, **options, **workflow_args).segment()
        rasters[name] = [read_result(output, index) for index in indices]
    return rasters


def filter_step(property_name, minimum, units="px"):
    return dict(method="filter_instances", criteria={property_name: (minimum, None)}, units=units)


def combine_step(*names):
    return dict(method="complementary", inputs=list(names), output="final", overlap_threshold=.5)


def prep_inputs(tmp_path, arrays, times=1):
    """Write labeled synthetic signals with one input channel per predictor."""
    movie = np.stack([np.stack(frames, axis=1) for frames in arrays])
    assert len(movie) == times
    source = tmp_path / "source.ome.tif"
    tifffile.imwrite(source, movie, ome=True, photometric="minisblack", metadata={"axes": "TZCYX"})
    return source, movie


def predict_plane(image):
    return image[0]


def predict_stack(image):
    return image[:, 0]


def simple_sources(method="custom2D"):
    model = predict_plane if method == "custom2D" else predict_stack
    return [dict(name=name, method=method, model=model, input_channels=[index])
            for index, name in enumerate(("a", "b"))]


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("order", ["complementary", "reference", "symmetric", "refinement", "sequential"])
@pytest.mark.parametrize("placement", ["source", "final", "both"])
def test_matches_explicit_standalone_stages(tmp_path, ndim, order, placement):
    source, sources, options, refine, recovery, spacing, movie = acquisition(tmp_path, ndim, empty=True)
    original = source.read_bytes()
    size = "area" if ndim == 2 else "central_plane_area"
    if placement != "final":
        sources[0]["postprocessing_args"] = [filter_step(size, 15)]
        sources[1]["postprocessing_args"] = [dict(method="dilation", radius=1, radius_units="px",
                                                  scope="plane")]
    final = [dict(method="closing", radius=1, radius_units="px", scope="plane")] if placement != "source" else None
    if order == "complementary":
        operations = [combine_step("body", "reference", "extra")]
    elif order in ("reference", "symmetric"):
        operations = [dict(method="consensus", mode=order, inputs=["body", "reference", "extra"],
                           output="final", overlap_threshold=.5, min_agreement=2)]
    elif order == "refinement":
        sources = sources[:2]
        operations = [dict(refine, output="final", protrusion_recovery_args=recovery)]
    else:
        operations = [dict(combine_step("body", "extra"), output="mixed"),
                      dict(refine, target="mixed", output="trim"),
                      dict(method="consensus", mode="reference", inputs=["trim", "reference"],
                           output="final", overlap_threshold=.4, min_agreement=2)]

    before = deepcopy(sources), deepcopy(operations), deepcopy(final)
    independent = independent_predictions(tmp_path / "raw", source, options, sources, range(3))
    expected = []
    for t in range(3):
        frames = {name: stack[t] for name, stack in independent.items()}
        if placement != "final":
            body = frames["body"]
            if ndim == 2:
                frames["body"] = filter_raster(body[0], {"area": (15, None)})[None]
            else:
                frames["body"] = filter_raster(body, {"central_plane_area": (15, None)})
            frames["reference"] = np.stack([morph_instances(plane, "dilation", radius=1)
                                           for plane in frames["reference"]])
        outputs, _ = standalone(frames, operations, spacing)
        result = outputs["final"]
        if final:
            result = np.stack([morph_instances(plane, "closing", radius=1) for plane in result])
        expected.append((outputs, result))

    operation_calls = []

    def next_inputs():
        t, i = divmod(len(operation_calls), len(operations))
        operation_calls.append((t, i))
        return expected[t][0], operations[i]

    def compare_combination(labels, **kwargs):
        outputs, operation = next_inputs()
        for raster, name in zip(labels, operation["inputs"]):
            np.testing.assert_array_equal(raster, outputs[name])
        return combine_segmentations(labels, **kwargs)

    def compare_refinement(target, reference, **kwargs):
        outputs, operation = next_inputs()
        for raster, name in zip((target, reference), (operation["target"], operation["reference"])):
            np.testing.assert_array_equal(raster[None] if ndim == 2 else raster, outputs[name])
        return refine_segmentation_to_reference(target, reference, **kwargs)

    results = tmp_path / "combined"
    experiment = cellSegTrack(source, str(results), segmentation_args=sources,
                              combined_segmentation_args=operations, postprocessing_args=final, **options)
    with (patch.object(workflow, "combine_segmentations", side_effect=compare_combination),
          patch.object(workflow, "refine_segmentation_to_reference", side_effect=compare_refinement)):
        experiment.segment()
    assert len(operation_calls) == 3 * len(operations)
    assert (sources, operations, final) == before
    for t, (_, result) in enumerate(expected):
        np.testing.assert_array_equal(read_result(results, t), result.astype(np.uint16), strict=True)
    assert not read_result(results, 1).any()
    assert source.read_bytes() == original


def test_source_filter_can_recover_suppressed_prediction(tmp_path):
    primary = np.zeros((1, 25, 30), np.uint16)
    secondary = primary.copy()
    primary[:, 8:12, 8:12] = 3
    primary[:, 16:22, 19:25] = 9
    secondary[:, 6:15, 6:15] = 7
    source, _ = prep_inputs(tmp_path, [(primary, secondary)])
    criterion = [filter_step("area", 25)]
    for before in (False, True):
        sources = simple_sources()
        if before:
            sources[0]["postprocessing_args"] = criterion
        destination = tmp_path / f"filter-before-{before}"
        cellSegTrack(source, str(destination), analysis_channel=0, segmentation_args=sources,
                     combined_segmentation_args=combine_step("a", "b"),
                     postprocessing_args=None if before else criterion).segment()
        obtained = read_result(destination)
        expected = primary == 9
        if before:
            expected |= secondary > 0
        np.testing.assert_array_equal(obtained > 0, expected)


@pytest.mark.parametrize("scope,units", [("plane", "um"), ("volume", "px")])
def test_mixed_tiled_and_direct_sources_with_partial_calibration(tmp_path, scope, units):
    source, files, indices, images, options = fixture_settings(tmp_path)
    options["calibration"] = {"voxel_size_um": [None, .6, .9]}
    configs = configurations()
    sources = [configs[0], configs[1]]
    # Pixel association and resampling use the existing native path without requiring axial calibration.
    sources[0]["concatenation3D_args"]["distance_th_units"] = "px"
    sources[1]["preprocessing_args"] = []
    sources[0]["tiling_args"] = dict(core_shape=(15, 19), halo=(6, 8), overlap_threshold=.3,
                                     min_intersection=4, ambiguity_margin=.05)
    sources[0]["postprocessing_args"] = [filter_step("central_plane_area", 20, "um")]
    final = [dict(method="dilation", scope=scope, radius=1, radius_units=units)]
    raw = independent_predictions(tmp_path / "raw", source, options, sources, indices)
    expected = []
    for plane, volume in zip(raw["plane"], raw["volume"]):
        plane = filter_raster(plane, {"central_plane_area": (20, None)}, spacing=(1., .6, .9))
        result, _ = combine_segmentations([plane, volume], overlap_threshold=.5)
        if scope == "plane":
            result = np.stack([morph_instances(item, "dilation", radius=1, spacing=(.6, .9))
                               for item in result])
        else:
            result = morph_instances(result, "dilation", radius=1)
        expected.append(result)

    results = tmp_path / "result"
    original_bytes = {file: file.read_bytes() for file in files}
    cfg = dict(options, segmentation_args=sources, combined_segmentation_args=combine_step("plane", "volume"),
               postprocessing_args=final)
    cellSegTrack(source, str(results), **cfg).segment()
    for index, result in zip(indices, expected):
        np.testing.assert_array_equal(read_result(results, index), result)
    model_free = cellSegTrack(source, str(results), **options)
    model_free.track()
    model_free.load()
    assert model_free._seg_args["model"] is None
    tracked = np.stack([read_result(results, index) for index in indices])
    np.testing.assert_array_equal(tracked > 0, np.asarray(expected) > 0)
    # The first loaded batch can be shorter than the experiment.
    times = list(model_free.batch_times_list_global)
    check_cells(model_free.jitcells, tracked[times], images[times, :, 1], "weighted_centroid")
    assert original_bytes == {file: file.read_bytes() for file in files}


@pytest.mark.parametrize("stage", ["source", "final"])
def test_late_postprocessing_error_leaves_combined_destination_empty(tmp_path, stage):
    a = np.zeros((1, 19, 23), np.uint16)
    b = a.copy()
    a[0, 5:13, 5:13] = 5
    later = np.zeros_like(a)
    later[0, 8, 8] = 5
    source, _ = prep_inputs(tmp_path, [(a, b), (later, b)], times=2)
    original = source.read_bytes()
    cfg = simple_sources()
    operation = [dict(method="erosion", radius=1, radius_units="px", on_empty="raise")]
    if stage == "source":
        cfg[0]["postprocessing_args"] = operation
    destination = tmp_path / "result"
    experiment = cellSegTrack(source, str(destination), analysis_channel=0, segmentation_args=cfg,
                              combined_segmentation_args=combine_step("a", "b"),
                              postprocessing_args=operation if stage == "final" else None)
    with pytest.raises(ValueError, match="would remove instance"):
        experiment.segment()
    assert sorted(p.name for p in destination.iterdir()) == ["backup"]
    assert source.read_bytes() == original


def test_active_combination_does_not_replace_existing_destination(tmp_path):
    labels = np.zeros((1, 12, 16), np.uint16)
    source, _ = prep_inputs(tmp_path, [(labels, labels)])
    destination = tmp_path / "results"
    settings = simple_sources()
    experiment = cellSegTrack(source, str(destination), analysis_channel=0, segmentation_args=settings,
                              combined_segmentation_args=combine_step("a", "b"),
                              postprocessing_args=[filter_step("area", 6)])
    (destination / "0.npy").write_bytes(b"existing results")
    prior = result_bytes(destination)
    experiment.segment()
    selected = Path(experiment.path_to_save)
    assert selected != destination and selected.parent == destination.parent
    assert np.load(selected / "0.npy").shape == labels.shape
    assert result_bytes(destination) == prior


@pytest.mark.parametrize("step,arguments", [
    ("erosion", {"radius": 1}),
    ("dilation", {"radius": 1}),
    ("opening", {"radius": 1}),
    ("closing", {"radius": 1}),
    ("fill_holes", {"max_hole_size": 4}),
    ("remove_fragments", {"min_size": 4}),
    ("largest_component", {}),
])
def test_approved_morphology_on_final_output(tmp_path, step, arguments):
    raster = np.zeros((1, 15, 19), np.uint16)
    raster[0, 4:11, 5:13] = 8
    raster[0, 7:9, 7:9] = 0
    raster[0, 1, 1] = 8
    source, _ = prep_inputs(tmp_path, [(raster, np.zeros_like(raster))])
    config = simple_sources("custom3D")
    before = tmp_path / "before"
    after = tmp_path / "after"
    options = dict(analysis_channel=0, segmentation_args=config, combined_segmentation_args=combine_step("a", "b"))
    cellSegTrack(source, str(before), **options).segment()
    operation = dict(method=step, **arguments)
    if "radius" in arguments:
        operation["radius_units"] = "px"
    elif arguments:
        operation["units"] = "px"
    cellSegTrack(source, str(after), **options, postprocessing_args=[operation]).segment()
    expected = morph_instances(read_result(before)[0], step, **arguments)
    np.testing.assert_array_equal(read_result(after), expected[None])


@pytest.mark.parametrize("local", [False, True])
def test_explicit_singleton_volume_requires_axial_calibration(tmp_path, local):
    raster = np.zeros((1, 16, 20), np.uint16)
    raster[0, 3:8, 4:9] = 3
    source, _ = prep_inputs(tmp_path, [(raster, np.zeros_like(raster))])
    config = simple_sources("custom3D")
    rule = [filter_step("volume", 10, "um")]
    if local:
        config[0]["postprocessing_args"] = rule
    options = dict(analysis_channel=0, segmentation_args=config,
                   combined_segmentation_args=combine_step("a", "b"),
                   postprocessing_args=None if local else rule)
    destination = tmp_path / "result"
    with pytest.raises(ValueError, match="requires physical calibration for Z"):
        cellSegTrack(source, str(destination), **options,
                     calibration={"voxel_size_um": (None, .5, .5)})
    assert not destination.exists()
    cellSegTrack(source, str(destination), **options,
                 calibration={"voxel_size_um": (2., .5, .5)}).segment()
    np.testing.assert_array_equal(read_result(destination) > 0, raster > 0)
