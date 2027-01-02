"""Public single-source workflow parity and failure checks."""
from pathlib import Path

from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pytest
import tifffile
from scipy import ndimage as ndi

from qlivecell import cellSegTrack
from qlivecell.analysis import filter_instances, measure_instances, morph_instances, select_instance_ids
from qlivecell.celltrack import celltrack as workflow
from qlivecell.celltrack.core.tools.cell_tools import outline_from_mask_nb
from qlivecell.celltrack.core.tools.ct_tools import compute_labels_stack
from test_cell_discontinuities import check_caches
from test_segmentation_workflow import cell_bytes, result_bytes


def write_source(tmp_path, labels, axes, *, ome_calibration=None):
    source = tmp_path / "source.ome.tif"
    image = np.where(labels != 0, 100 + labels, 1).astype(np.uint16)
    tifffile.imwrite(source, image, ome=True, photometric="minisblack",
                     metadata=dict(ome_calibration or {}, axes=axes))
    return source, image


def area_filter(minimum, *, units="um"):
    return dict(method="filter_instances", criteria={"area": (minimum, None)}, units=units)


def filter_raster(labels, criteria, spacing=None):
    measured = measure_instances(labels, properties=criteria, spacing=spacing)
    return filter_instances(labels, select_instance_ids(measured, criteria))


def read_result(destination, index=0):
    return np.load(destination / f"{index}.npy", allow_pickle=False)


def check_cells(cells, labels, image, center_method):
    rebuilt = compute_labels_stack(np.zeros(labels.shape, np.uint16), cells)
    np.testing.assert_array_equal(rebuilt, labels)
    for cell in cells:
        for index, t in enumerate(cell.times):
            for plane, z in enumerate(cell.zs[index]):
                mask = np.argwhere(labels[t, z] == cell.label + 1)[:, ::-1].copy()
                np.testing.assert_array_equal(cell.masks[index][plane], mask)
                np.testing.assert_array_equal(cell.outlines[index][plane], outline_from_mask_nb(mask))
    check_caches(cells, image, center_method)


@pytest.mark.parametrize("axes", ["YX", "ZYX", "TYX", "TZYX"])
@pytest.mark.parametrize("named", [False, True])
def test_yx_defaults_for_single_plane_and_time_lapse(tmp_path, axes, named):
    sections = np.zeros((2, 1, 21, 28), np.uint16)
    sections[:, 0, 3:10, 4:11] = 4
    sections[:, 0, 6, 8] = 0
    sections[:, 0, 12, 21] = 8
    sections[1, 0, 2:6, 20:24] = 8
    data = sections if axes == "TZYX" else sections[:, 0] if axes == "TYX" else (
        sections[0] if axes == "ZYX" else sections[0, 0]
    )
    source, image = write_source(tmp_path, data, axes)
    original = source.read_bytes()
    calls = []

    def predictor(plane, *, token):
        calls.append(token)
        return np.where(plane[0] > 1, plane[0] - 100, 0)

    method = dict(method="custom2D", model=predictor, token=17, compute_center_method="weighted_centroid")
    calibration = {"voxel_size_um": (None, .5, .75)}
    untreated = tmp_path / "untreated"
    cellSegTrack(source, str(untreated), segmentation_args=method, calibration=calibration).segment()
    criteria = {"area": (8, None), "equivalent_diameter": (3, None),
                "maximum_diameter": (3, None), "solidity": (.75, None)}
    local = [dict(method="filter_instances", criteria=criteria)]
    final = [dict(method="closing", radius=.8)]
    saved_local, saved_final = deepcopy(local), deepcopy(final)
    method["postprocessing_args"] = local
    settings = [dict(method, name="tissue")] if named else method
    destination = tmp_path / "postprocessed"
    experiment = cellSegTrack(source, str(destination), segmentation_args=settings,
                              postprocessing_args=final, calibration=calibration)
    assert experiment._seg_args["model"] is predictor
    experiment.segment()

    expected = []
    for t in range(experiment.total_times):
        plane = read_result(untreated, t)[0]
        filtered = filter_raster(plane, criteria, spacing=(.5, .75))
        closed = morph_instances(filtered, "closing", radius=.8, spacing=(.5, .75))
        assert np.count_nonzero(filtered) < np.count_nonzero(plane)
        assert np.count_nonzero(closed) > np.count_nonzero(filtered)
        np.testing.assert_array_equal(read_result(destination, t), closed[None])
        expected.append(closed[None])
    assert calls == [17] * (2 * experiment.total_times)
    assert (local, final) == (saved_local, saved_final)
    assert method["postprocessing_args"] is local
    assert source.read_bytes() == original
    check_cells(experiment.jitcells, np.asarray(expected[-1:]),
                image.reshape(experiment.total_times, 1, *image.shape[-2:])[-1:], "weighted_centroid")


@pytest.mark.parametrize("operation", [
    dict(method="filter_instances", criteria={"volume": (.5, None)}),
    dict(method="filter_instances", criteria={"equivalent_diameter": (0, None), "z_extent": (0, None)}),
    dict(method="filter_instances", criteria={"border_distance": (0, None)}, border_axes="z"),
    dict(method="dilation", radius=1, scope="volume"),
])
def test_explicit_singleton_volume_needs_its_physical_axes(tmp_path, operation):
    labels = np.zeros((1, 16, 20), np.uint16)
    labels[:, 5:9, 6:11] = 13
    source, _ = write_source(tmp_path, labels, "ZYX",
                             ome_calibration={"PhysicalSizeY": .5, "PhysicalSizeX": .75})
    settings = dict(method="custom3D", model=lambda volume: labels)
    destination = tmp_path / "result"
    with pytest.raises(ValueError, match="requires physical calibration for Z"):
        cellSegTrack(source, str(destination), segmentation_args=settings, postprocessing_args=[operation])
    assert not destination.exists()
    experiment = cellSegTrack(source, str(destination), segmentation_args=settings,
                              calibration={"voxel_size_um": (1.8, None, None)},
                              postprocessing_args=[operation])
    experiment.segment()
    if operation["method"] == "dilation":
        expected = morph_instances(labels, "dilation", radius=1, spacing=(1.8, .5, .75))
    else:
        criteria = operation["criteria"]
        measured = measure_instances(labels, properties=criteria, spacing=(1.8, .5, .75),
                                     border_axes=operation.get("border_axes", "zyx"))
        expected = filter_instances(labels, select_instance_ids(measured, criteria))
    np.testing.assert_array_equal(read_result(destination), expected)


def test_singleton_switches_dimensions_in_operation_order(tmp_path):
    labels = np.zeros((1, 17, 24), np.uint16)
    labels[:, 5:9, 6:11] = 23
    source, _ = write_source(tmp_path, labels, "ZYX")
    settings = dict(method="custom3D", model=lambda volume: labels,
                    postprocessing_args=[dict(method="dilation", radius=1, radius_units="px", scope="volume")])
    final = [area_filter(21, units="px")]
    destination = tmp_path / "result"
    experiment = cellSegTrack(source, str(destination), segmentation_args=settings, postprocessing_args=final)
    experiment.segment()
    grown = morph_instances(labels, "dilation", radius=1)
    expected = filter_raster(grown[0], final[0]["criteria"])[None]
    assert np.count_nonzero(expected) > np.count_nonzero(labels)
    assert not np.any(filter_raster(labels[0], final[0]["criteria"]))
    np.testing.assert_array_equal(read_result(destination), expected)


@pytest.mark.parametrize("variant", ["associated", "independent", "custom3D"])
@pytest.mark.parametrize("scope", ["plane", "volume"])
def test_morphology_on_native_multiplane_and_direct_geometry(tmp_path, variant, scope):
    labels = np.zeros((4, 24, 31), np.uint16)
    labels[1:3, 5:11, 6:12] = 37
    labels[:, 17:20, 23:26] = 18
    labels[1, 7, 8] = 0
    source, image = write_source(tmp_path, labels, "ZYX")
    before = tmp_path / "before"
    final = tmp_path / "after"
    if variant == "custom3D":
        method = dict(method=variant, model=lambda volume: labels)
    else:
        method = dict(method="custom2D", model=lambda plane: np.where(plane[0] > 1, plane[0] - 100, 0))
    method["compute_center_method"] = "centroid"
    cross_z = dict(do_3Dconcatenation=variant != "independent", centroid_method="geometric",
                   correction_method=None, distance_th_units="px", distance_th=4, min_cell_planes=1)
    spacing = (1.3, .5, .75)
    options = dict(segmentation_args=method, concatenation3D_args=cross_z,
                   calibration={"voxel_size_um": spacing})
    cellSegTrack(source, str(before), **options).segment()
    experiment = cellSegTrack(source, str(final), **options, postprocessing_args=[
        dict(method="dilation", scope=scope, radius=1.3),
    ])
    experiment.segment()
    native = read_result(before)
    if scope == "plane":
        expected = np.asarray([morph_instances(plane, "dilation", radius=1.3, spacing=spacing[1:])
                               for plane in native])
    else:
        expected = morph_instances(native, "dilation", radius=1.3, spacing=spacing)
    assert set(np.unique(expected)) == set(np.unique(native))
    np.testing.assert_array_equal(read_result(final), expected)
    check_cells(experiment.jitcells, expected[None], image[None], "centroid")


def test_representative_plane_area_removes_complete_3d_identity(tmp_path):
    labels = np.zeros((3, 25, 30), np.uint16)
    labels[:, 3:6, 4:7] = 11
    labels[0, 3:9, 4:9] = 11
    labels[:, 14:19, 20:25] = 42
    source, _ = write_source(tmp_path, labels, "ZYX")
    settings = dict(method="custom3D", model=lambda volume: labels)
    criteria = {"central_plane_area": (12, None)}
    destination = tmp_path / "result"
    experiment = cellSegTrack(source, str(destination), segmentation_args=settings,
                              calibration={"voxel_size_um": (None, 1., 1.)},
                              postprocessing_args=[dict(method="filter_instances", criteria=criteria)])
    experiment.segment()
    expected = filter_raster(labels, criteria, spacing=(1., 1., 1.))
    assert set(np.unique(expected)) == {0, 42}
    np.testing.assert_array_equal(read_result(destination), expected)
    assert [cell.label for cell in experiment.jitcells] == [41]


@pytest.mark.parametrize("method", ["custom2D", "custom3D"])
def test_tiling_and_resampling_use_native_postprocessing(tmp_path, method):
    labels = np.zeros((3, 26, 34), np.uint16)
    labels[:, 4:17, 5:18] = 19
    labels[:, 19:22, 24:27] = 25
    source, _ = write_source(tmp_path, labels, "ZYX")
    calls = []

    def predict(image):
        calls.append(image.shape)
        signal = image[0] if method == "custom2D" else image[:, 0]
        return ndi.label(signal > 50)[0]

    options = dict(segmentation_args=dict(method=method, model=predict),
                   concatenation3D_args=dict(centroid_method="geometric", correction_method=None,
                                            distance_th_units="px", min_cell_planes=1),
                   preprocessing_args=[dict(method="spatial_resampling", scope="plane", scale=2)],
                   tiling_args=dict(core_shape=(19, 23) if method == "custom2D" else (2, 19, 23),
                                    halo=(8, 8) if method == "custom2D" else (1, 8, 8),
                                    overlap_threshold=.2, min_intersection=2, ambiguity_margin=0))
    before = tmp_path / "before"
    after = tmp_path / "after"
    cellSegTrack(source, str(before), **options).segment()
    untreated = read_result(before)
    n_calls = len(calls)
    assert n_calls > 3 and untreated.shape == labels.shape
    criteria = {"central_plane_area": (50, None)}
    cellSegTrack(source, str(after), **options, postprocessing_args=[
        dict(method="filter_instances", criteria=criteria, units="px"),
    ]).segment()
    assert len(calls) == 2 * n_calls
    expected = filter_raster(untreated, criteria)
    assert 0 < np.count_nonzero(expected) < np.count_nonzero(untreated)
    np.testing.assert_array_equal(read_result(after), expected)


@pytest.mark.parametrize("tracking", ["greedy", "hungarian"])
def test_empty_observation_tracking_and_model_free_reopening(tmp_path, tracking):
    labels = np.zeros((3, 20, 28), np.uint16)
    labels[[0, 2], 5:11, 7:13] = 9
    labels[:, 14, 21] = 16
    source, image = write_source(tmp_path, labels, "TYX")
    original = source.read_bytes()

    def predictor(plane):
        return np.where(plane[0] > 1, plane[0] - 100, 0)

    destination = tmp_path / "result"
    distance_key = "distance_th_units" if tracking == "greedy" else "distance_units"
    track_settings = {"method": tracking, distance_key: "px", "z_th_units": "planes"}
    experiment = cellSegTrack(source, str(destination), segmentation_args=dict(method="custom2D", model=predictor),
                              postprocessing_args=[area_filter(10, units="px")], tracking_args=track_settings)
    experiment.segment()
    original_masks = [read_result(destination, t) for t in range(3)]
    assert not original_masks[1].any()
    assert np.count_nonzero(original_masks[0]) == np.count_nonzero(original_masks[2]) == 36

    model_free = cellSegTrack(source, str(destination), tracking_args=track_settings,
                             postprocessing_args=[area_filter(1_000, units="px")])
    with patch.object(workflow, "postprocess_labels", side_effect=AssertionError("unexpected processing")):
        model_free.track()
        model_free.load()
        destination = Path(model_free.path_to_save)
    tracked = np.stack([read_result(destination, t) for t in range(3)])
    np.testing.assert_array_equal(tracked > 0, np.asarray(original_masks) > 0)
    assert [(cell.label, list(cell.times)) for cell in model_free.jitcells] == [(0, [0]), (1, [2])]
    check_cells(model_free.jitcells, tracked, image[:, None], "weighted_centroid")
    assert model_free._seg_args["model"] is None
    assert source.read_bytes() == original


@pytest.mark.parametrize("settings", [None, []])
def test_disabled_postprocessing_keeps_files_and_cells_exact(tmp_path, settings):
    labels = np.zeros((1, 18, 21), np.uint16)
    labels[:, 5:9, 3:8] = 58
    source, _ = write_source(tmp_path, labels, "ZYX")
    before = tmp_path / "before"
    after = tmp_path / "after"
    method = dict(method="custom3D", model=lambda volume: labels)
    control = cellSegTrack(source, str(before), segmentation_args=method)
    control.segment()
    experiment = cellSegTrack(source, str(after), segmentation_args=dict(method, postprocessing_args=settings),
                              postprocessing_args=settings)
    with patch.object(workflow, "postprocess_labels", side_effect=AssertionError("unexpected processing")):
        experiment.segment()
    assert result_bytes(after) == result_bytes(before)
    assert cell_bytes(experiment) == cell_bytes(control)


@pytest.mark.parametrize("operations, error, message", [
    ({"method": "erosion"}, TypeError, "must be a list"),
    ([None], TypeError, "must be a dictionary"),
    ([dict(method="made_up")], ValueError, "Unsupported postprocessing method"),
    ([dict(method="dilation", radius=1)], ValueError, "requires physical calibration for Y, X"),
    ([dict(method="erosion", radius=1, scope="bad")], ValueError, "scope='plane'"),
    ([dict(method="filter_instances", criteria={"area": (0, None), "volume": (0, None)})],
     ValueError, "measurement 'area'.*unsupported for ZYX"),
])
@pytest.mark.parametrize("local", [False, True])
def test_invalid_config_fails_before_backend(tmp_path, operations, error, message, local):
    source, _ = write_source(tmp_path, np.zeros((12, 15), np.uint16), "YX")

    def unexpected(image):
        raise AssertionError("ran inference")

    method = dict(method="custom2D", model=unexpected)
    if local:
        method["postprocessing_args"] = operations
        operations = None
    destination = tmp_path / "result"
    with pytest.raises(error, match=message):
        cellSegTrack(source, str(destination), segmentation_args=method, postprocessing_args=operations)
    assert not destination.exists()


@pytest.mark.parametrize("local", [False, True])
def test_combined_workflows_reject_invalid_postprocessing_before_inference(tmp_path, local):
    source, _ = write_source(tmp_path, np.zeros((12, 15), np.uint16), "YX")
    config = [dict(method="dilation", radius=1)]
    shared = dict(method="custom2D", model=lambda image: pytest.fail("ran inference"))
    named = [dict(shared, name="a"), dict(shared, name="b", postprocessing_args=config if local else [])]
    combined = [dict(method="complementary", inputs=["a", "b"], output="final", overlap_threshold=.5)]
    destination = tmp_path / "result"
    with pytest.raises(ValueError, match="requires physical calibration for Y, X"):
        cellSegTrack(source, str(destination), segmentation_args=named, combined_segmentation_args=combined,
                     postprocessing_args=None if local else config)
    assert not destination.exists()


@pytest.mark.parametrize("rerun", [False, True])
def test_late_postprocessing_failure_leaves_previous_files_intact(tmp_path, rerun):
    labels = np.zeros((2, 21, 30), np.uint16)
    labels[0, 5:13, 6:14] = 5
    labels[1, 5, 6] = 5
    source, _ = write_source(tmp_path, labels, "TYX")
    image_bytes = source.read_bytes()

    def predict(plane):
        return (plane[0] > 1).astype(np.uint16)

    method = dict(method="custom2D", model=predict)
    destination = tmp_path / "result"
    if rerun:
        cellSegTrack(source, str(destination), segmentation_args=method).segment()
    tracker = cellSegTrack(source, str(destination), segmentation_args=method, postprocessing_args=[
        dict(method="erosion", radius=2, radius_units="px", on_empty="raise"),
    ])
    before = result_bytes(destination)
    with pytest.raises(ValueError, match="would remove instance"):
        tracker.segment()
    assert result_bytes(destination) == before
    assert not list(destination.glob(".postprocessing-*"))
    assert source.read_bytes() == image_bytes


@pytest.mark.parametrize("existing", ["fresh", "canonical", "legacy"])
def test_draft_publication_failure_preserves_previous_results(tmp_path, existing):
    labels = np.zeros((2, 21, 30), np.uint16)
    labels[:, 5:13, 6:14] = 5
    source, _ = write_source(tmp_path, labels, "TYX")
    method = dict(method="custom2D", model=lambda plane: (plane[0] > 1).astype(np.uint16))
    destination = tmp_path / "result"
    if existing != "fresh":
        cellSegTrack(source, str(destination), segmentation_args=method).segment()
    if existing == "legacy":
        (destination / "metadata.json").rename(destination / "info.json")
    tracker = cellSegTrack(source, str(destination), segmentation_args=method, postprocessing_args=[
        dict(method="erosion", radius=1, radius_units="px"),
    ])
    before = result_bytes(destination)
    replace = workflow.os.replace

    def fail_on_second_raster(origin, target):
        if Path(target) == Path(tracker.path_to_save) / "1.npy":
            raise OSError("test publication failure")
        return replace(origin, target)

    with patch.object(workflow.os, "replace", side_effect=fail_on_second_raster):
        with pytest.raises(OSError, match="test publication failure"):
            tracker.segment()
    assert result_bytes(destination) == before
    assert Path(tracker.path_to_save) == destination
    assert not list(tmp_path.glob(".qlivecell-result-*"))
    tracker.segment()
    selected = Path(tracker.path_to_save)
    if existing == "fresh":
        assert selected == destination
    else:
        assert selected != destination and result_bytes(destination) == before
    assert (selected / "metadata.json").is_file()
    assert not (selected / "info.json").exists()
    assert np.count_nonzero(read_result(selected)) == 36


def test_disabled_combined_configuration_never_reaches_predictor(tmp_path):
    labels = np.zeros((12, 15), np.uint16)
    labels[3:7, 4:8] = 4
    source, _ = write_source(tmp_path, labels, "YX")
    calls = []

    def predict(image):
        calls.append(image.shape)
        return (image[0] > 1).astype(np.uint16)

    named = [dict(method="custom2D", model=predict, name="a", postprocessing_args=None),
             dict(method="custom2D", model=predict, name="b", postprocessing_args=[])]
    combined = [dict(method="complementary", inputs=["a", "b"], output="final", overlap_threshold=.5)]
    destination = tmp_path / "result"
    tracker = cellSegTrack(source, str(destination), segmentation_args=named,
                           combined_segmentation_args=combined, postprocessing_args=[])
    tracker.segment()
    assert len(calls) == 2
    np.testing.assert_array_equal(read_result(destination)[0] > 0, labels > 0)


def test_inner_publication_uses_copy_when_hardlinks_are_unavailable(tmp_path):
    labels = np.zeros((18, 22), np.uint16)
    labels[6:12, 8:14] = 2
    source, _ = write_source(tmp_path, labels, "YX")
    method = dict(method="custom2D", model=lambda plane: (plane[0] > 1).astype(np.uint16))
    destination = tmp_path / "result"
    cellSegTrack(source, str(destination), segmentation_args=method).segment()
    staged = tmp_path / "postprocessed"
    cellSegTrack(source, str(staged), segmentation_args=method, postprocessing_args=[
        dict(method="erosion", radius=1, radius_units="px"),
    ]).segment()
    tracker = cellSegTrack(source, str(destination), segmentation_args=method)
    with patch.object(workflow.os, "link", side_effect=OSError("hard links unavailable")):
        tracker._publish_postprocessed_segmentation(str(staged))
    assert np.count_nonzero(read_result(destination)) == 16


def test_failed_rollback_retains_and_reports_recovery_directory(tmp_path):
    labels = np.zeros((3, 21, 30), np.uint16)
    labels[:, 5:13, 6:14] = 5
    source, _ = write_source(tmp_path, labels, "TYX")
    method = dict(method="custom2D", model=lambda plane: (plane[0] > 1).astype(np.uint16))
    destination = tmp_path / "result"
    cellSegTrack(source, str(destination), segmentation_args=method).segment()
    previous = result_bytes(destination)
    staged = tmp_path / "postprocessed"
    cellSegTrack(source, str(staged), segmentation_args=method, postprocessing_args=[
        dict(method="erosion", radius=1, radius_units="px"),
    ]).segment()
    tracker = cellSegTrack(source, str(destination), segmentation_args=method)
    replace = workflow.os.replace

    def fail_publication_and_restoration(origin, target):
        if str(target) == str(destination / "2.npy"):
            raise OSError("injected publication failure")
        if str(target) == str(destination / "1.npy") and str(origin).endswith("/restore-1.npy"):
            raise OSError("injected restoration failure")
        return replace(origin, target)

    with patch.object(workflow.os, "replace", side_effect=fail_publication_and_restoration):
        with pytest.raises(RuntimeError, match="publication and rollback failed") as raised:
            tracker._publish_postprocessed_segmentation(str(staged))

    recovery, = destination.glob(".postprocessing-recovery-*")
    assert str(recovery) in str(raised.value)
    assert "1.npy: injected restoration failure" in str(raised.value)
    assert "injected publication failure" in str(raised.value.__context__)
    assert result_bytes(recovery) == previous
    assert (destination / "0.npy").read_bytes() == previous["0.npy"]
    assert (destination / "2.npy").read_bytes() == previous["2.npy"]
    assert np.count_nonzero(read_result(destination, 1)) == 36
    assert list(destination.glob(".postprocessing-*")) == [recovery]

    (recovery / "1.npy").replace(destination / "1.npy")
    assert (destination / "1.npy").read_bytes() == previous["1.npy"]
    reopened = cellSegTrack(source, str(destination))
    reopened.load()
    np.testing.assert_array_equal(read_result(destination, 1), labels[1:2] > 0)
