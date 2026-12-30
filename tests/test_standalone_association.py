"""Validate native standalone association and parity with cellSegTrack."""

from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell import associate_z_sections, cellSegTrack, combine_segmentations
from qlivecell.celltrack.core.dataclasses import MAX_CELL_LABEL
from qlivecell.celltrack.core.segmentation import segmentation_tools as tools


SETTINGS = {
    "weighted": dict(distance_th=3., distance_th_units="um"),
    "geometric": dict(distance_th=3., distance_th_units="um", centroid_method="geometric"),
    "iou": dict(association_method="reciprocal_overlap", overlap_metric="iou", overlap_threshold=.2),
    "relative": dict(association_method="reciprocal_overlap", overlap_metric="relative", overlap_threshold=.35),
    "hybrid": dict(association_method="hybrid_hungarian"),
}
SPACING = (1.7, .45, .8)


def observations():
    labels = np.zeros((6, 18, 23), dtype=np.uint64)
    outer = 2**64 - 17
    for z in range(5):
        left = outer if z % 2 else 4
        right = 4 if z % 2 else outer
        labels[z, 3:8, 3:9] = left
        labels[z, 4:6, 5:7] = 0
        labels[z, 10, 4] = left  # disconnected island with the same plane-local ID
        labels[z, 8:14, 14:19] = right
    labels[3, 8:14, 14:19] = 0  # no linking across this missing section
    labels[0, 15, 21] = 21  # isolated detection for minimum-plane filtering
    image = np.zeros(labels.shape, dtype=np.uint16)
    image[labels > 0] = 80
    image[1, 3:8, 3:9] = 120
    image[3, 3:8, 3:9] = 120
    image[2, :8, :10] = 2
    image[2, 10, 4] = 2
    image[4] = 0  # weighted-mode fallback on all-zero weights
    return labels, image


def workflow(source, destination, external, settings, spacing, *, mode="dictionary", second=None, analysis_channel=None):
    first_planes = iter(external)
    first = dict(method="custom2D", input_channels=[0], model=lambda image: next(first_planes))
    args = {}
    if mode == "dictionary":
        args.update(segmentation_args=first, concatenation3D_args=settings)
    else:
        sources = [dict(first, name="first", concatenation3D_args=settings)]
        args["segmentation_args"] = sources
        if mode == "combined":
            second_labels, second_settings = second
            second_planes = iter(second_labels)
            sources.append(dict(method="custom2D", input_channels=[0], model=lambda image: next(second_planes),
                                name="second", concatenation3D_args=second_settings))
            args["combined_segmentation_args"] = [dict(method="complementary", inputs=["first", "second"],
                                                       output="joined", overlap_threshold=.5)]
    tracker = cellSegTrack(source, str(destination), calibration={"voxel_size_um": spacing},
                           analysis_channel=analysis_channel, **args)
    tracker.segment()
    entry = destination / "0.npy"
    return np.load(entry), entry.read_bytes()


def check_geometry(section_labels, output, report):
    assert output.shape == section_labels.shape and output.dtype == np.uint16
    assert np.all((output == 0) | (section_labels != 0))
    before, after = 0, 0
    for z, mapping in enumerate(report["section_to_output"]):
        assert set(mapping) == set(np.unique(section_labels[z])) - {0}
        known = []
        for external_id, internal_id in mapping.items():
            assert np.all(output[z][section_labels[z] == external_id] == internal_id)
            if internal_id > 0:
                known.append(internal_id)
        assert len(set(known)) == len(known)  # one predicted object per identity per plane
        before += len(mapping)
        after += len(known)
    assert before == report["input_sections"]
    assert after == report["retained_sections"]
    assert before - after == report["removed_sections"]


@pytest.mark.parametrize("method", SETTINGS)
@pytest.mark.parametrize("correction,policy", [(None, "remove"), ("valley", "remove"), ("valley", "closest")])
def test_exact_public_raster_parity(tmp_path, method, correction, policy):
    labels, image = observations()
    source = tmp_path / "source.ome.tif"
    tifffile.imwrite(source, image, ome=True, photometric="minisblack", metadata={"axes": "ZYX"})
    raw_image = source.read_bytes()
    settings = dict(SETTINGS[method], correction_method=correction, correction_passes=3,
                    near_th_cellbarriers=0, min_cell_planes=2)
    settings["barrier_section_policy"] = policy
    supplied = image if method == "weighted" or correction == "valley" else None
    before_labels, before_image, before_settings = labels.tobytes(), image.tobytes(), settings.copy()
    labels.flags.writeable = False
    image.flags.writeable = False
    isolated, report = associate_z_sections(labels, supplied, voxel_size_um=SPACING,
                                           concatenation3D_args=settings, return_report=True)
    public, saved = workflow(source, tmp_path / "public", labels, settings, SPACING)
    np.testing.assert_array_equal(isolated, public, strict=True)
    standalone = tmp_path / "standalone.npy"
    np.save(standalone, isolated)
    assert standalone.read_bytes() == saved
    assert labels.tobytes() == before_labels and image.tobytes() == before_image
    assert settings == before_settings and source.read_bytes() == raw_image
    assert isolated[0, 4, 5] == 0 and isolated[0, 10, 4] == isolated[0, 3, 3] > 0
    assert isolated[0, 15, 21] == 0
    if policy == "remove":
        assert (isolated[2, 3, 3] == 0) == (correction == "valley")
    assert isolated[2, 9, 15] != isolated[4, 9, 15] or isolated[4, 9, 15] == 0
    check_geometry(labels, isolated, report)


@pytest.mark.parametrize("method", ["geometric", "iou", "relative", "hybrid"])
def test_optional_image_is_numerically_irrelevant_without_valley(method):
    labels, image = observations()
    options = dict(SETTINGS[method], correction_method=None)
    empty_arg = associate_z_sections(labels, voxel_size_um=SPACING, concatenation3D_args=options)
    with_signal = associate_z_sections(labels, image, voxel_size_um=SPACING, concatenation3D_args=options)
    reversed_signal = associate_z_sections(labels, image[::-1], voxel_size_um=SPACING, concatenation3D_args=options)
    np.testing.assert_array_equal(with_signal, empty_arg, strict=True)
    np.testing.assert_array_equal(reversed_signal, empty_arg, strict=True)


@pytest.mark.parametrize("method,correction", [("weighted", None), *[(name, "valley") for name in SETTINGS]])
def test_image_required_for_active_fluorescence(method, correction):
    labels, _ = observations()
    options = dict(SETTINGS[method], correction_method=correction)
    with pytest.raises(ValueError, match="analysis_image is required"):
        associate_z_sections(labels, voxel_size_um=SPACING, concatenation3D_args=options)


@pytest.mark.parametrize("method", SETTINGS)
@pytest.mark.parametrize("passes", [1, 2, 4])
def test_existing_pass_counts(monkeypatch, method, passes):
    labels, image = observations()
    calls = []
    name = {"weighted": "assign_labels", "geometric": "assign_labels", "iou": "assign_labels_reciprocal_overlap",
            "relative": "assign_labels_reciprocal_overlap", "hybrid": "assign_labels_hybrid_hungarian"}[method]
    associate = getattr(tools, name)
    correct = tools.separate_concatenated_cells

    def recorded_association(*args, **kwargs):
        calls.append("associate")
        return associate(*args, **kwargs)

    def recorded_correction(*args):
        calls.append("valley")
        return correct(*args)

    monkeypatch.setattr(tools, name, recorded_association)
    monkeypatch.setattr(tools, "separate_concatenated_cells", recorded_correction)
    associate_z_sections(labels, image, voxel_size_um=SPACING,
                         concatenation3D_args=dict(SETTINGS[method], correction_passes=passes))
    assert calls == ["associate", "valley"] * passes + ["associate"]


def test_no_image_for_disabled_and_no_filtering(tmp_path):
    labels, image = observations()
    config = dict(do_3Dconcatenation=False, correction_method="unused", association_method="unused",
                  min_cell_planes=100)
    isolated, report = associate_z_sections(labels, concatenation3D_args=config, return_report=True)
    unique = np.unique(isolated)
    assert len(unique) == report["input_sections"] + 1 and report["removed_sections"] == 0
    check_geometry(labels, isolated, report)
    source = tmp_path / "disabled.ome.tif"
    tifffile.imwrite(source, image, ome=True, photometric="minisblack", metadata={"axes": "ZYX"})
    expected, _ = workflow(source, tmp_path / "disabled", labels, config, SPACING)
    np.testing.assert_array_equal(expected, isolated, strict=True)


def test_anisotropic_native_gate_and_pixel_steps():
    labels = np.zeros((2, 8, 10), dtype=np.uint64)
    labels[0, 4, 2] = 350
    labels[1, 4, 5] = 90
    args = dict(centroid_method="geometric", distance_th=2., correction_method=None)
    with pytest.raises(ValueError, match="requires X and Y"):
        associate_z_sections(labels, concatenation3D_args=args)
    calibrated = associate_z_sections(labels, voxel_size_um=(None, 1.8, .45), concatenation3D_args=args)
    different_z = associate_z_sections(labels, voxel_size_um=(999., 1.8, .45), concatenation3D_args=args)
    pixel = associate_z_sections(labels, concatenation3D_args=dict(args, distance_th_units="px"))
    assert calibrated[0, 4, 2] == calibrated[1, 4, 5] > 0
    np.testing.assert_array_equal(calibrated, different_z, strict=True)
    assert pixel[0, 4, 2] != pixel[1, 4, 5]
    exact = associate_z_sections(labels, voxel_size_um=(None, 1.8, .5),
                                 concatenation3D_args=dict(args, distance_th=1.5))
    assert exact[0, 4, 2] != exact[1, 4, 5]
    single = associate_z_sections(labels[:1], concatenation3D_args=args)
    assert single[0, 4, 2] == 1


@pytest.mark.parametrize("spacing", [(1., 2.), (1., 2., np.inf), (1., -.1, 1.), (None, True, 1.), "1 2 3"])
def test_invalid_calibration_reuses_native_validation(spacing):
    with pytest.raises(ValueError, match="voxel_size_um"):
        associate_z_sections(np.zeros((1, 2, 3), dtype=np.uint8), voxel_size_um=spacing,
                             concatenation3D_args={"do_3Dconcatenation": False})


@pytest.mark.parametrize("invalid", [np.zeros((2, 3)), np.zeros((2, 3, 4, 5)), np.zeros((2, 0, 4), dtype=int),
                                    np.zeros((2, 3, 4), dtype=bool), np.zeros((2, 3, 4)),
                                    np.full((2, 3, 4), -1), np.ma.zeros((2, 3, 4)), [[[]]]])
def test_reject_invalid_rasters(invalid):
    with pytest.raises(ValueError, match="raster|Raster"):
        associate_z_sections(invalid, concatenation3D_args={"do_3Dconcatenation": False})


@pytest.mark.parametrize("bad", [np.ones((2, 4, 3)), np.ones((2, 3, 4), dtype=complex), np.ma.ones((2, 3, 4))])
def test_bad_analysis_raster(bad):
    with pytest.raises(ValueError, match="analysis_image"):
        associate_z_sections(np.ones((2, 3, 4), dtype=np.int16), bad)


def test_all_background_and_inactive_validation():
    labels = np.zeros((3, 4, 5), dtype=np.uint64)
    empty, report = associate_z_sections(labels, concatenation3D_args=dict(association_method="reciprocal_overlap",
                                         overlap_threshold=.3, correction_method=None, correction_passes="unused"),
                                         return_report=True)
    assert not empty.any() and report == dict(input_sections=0, retained_sections=0, removed_sections=0,
                                               section_to_output=[{}, {}, {}])
    with pytest.raises(ValueError, match="Unknown 3D concatenation argument"):
        associate_z_sections(labels, concatenation3D_args=dict(do_3Dconcatenation=False, unknown=True))
    with pytest.raises(ValueError, match="overlap_threshold"):
        associate_z_sections(labels, concatenation3D_args=dict(association_method="reciprocal_overlap"))


def test_real_persistent_capacity_boundary():
    full = np.arange(1, MAX_CELL_LABEL + 3, dtype=np.uint32).reshape(1, 256, 256)
    config = dict(do_3Dconcatenation=False)
    with pytest.raises(OverflowError, match="Maximum cell label capacity"):
        associate_z_sections(full, concatenation3D_args=config)
    assert full[0, 0, 0] == 1 and full.max() == MAX_CELL_LABEL + 2
    full[0, 0, 0] = 0
    output = associate_z_sections(full, concatenation3D_args=config)
    assert output.max() == MAX_CELL_LABEL + 1 and output[0, 0, 0] == 0
    assert np.count_nonzero(output) == MAX_CELL_LABEL + 1


def test_read_only_file_and_noncontiguous_input(tmp_path):
    raster, image = observations()
    path = tmp_path / "external-predictions.npy"
    np.save(path, raster)
    native_file = np.load(path, mmap_mode="r", allow_pickle=False)
    original = path.read_bytes()
    options = dict(SETTINGS["iou"], correction_method=None)
    replay = associate_z_sections(native_file, concatenation3D_args=options)
    view = associate_z_sections(raster[:, :, ::-1], image[:, :, ::-1], concatenation3D_args=options)
    np.testing.assert_array_equal(replay[:, :, ::-1], view, strict=True)
    assert path.read_bytes() == original


def test_independent_sources_and_import_reopen(tmp_path):
    labels, image = observations()
    left, right = labels.copy(), labels.copy()
    left[:, :, 13:] = 0
    right[:, :, :13] = 0
    source = tmp_path / "independent.ome.tif"
    tifffile.imwrite(source, image, ome=True, photometric="minisblack", metadata={"axes": "ZYX"})
    first = dict(SETTINGS["geometric"], correction_method="valley", min_cell_planes=2, near_th_cellbarriers=0)
    second = dict(SETTINGS["relative"], correction_method=None, min_cell_planes=2)
    native_a = associate_z_sections(left, image, voxel_size_um=SPACING, concatenation3D_args=first)
    native_b = associate_z_sections(right, concatenation3D_args=second)
    expected, combined_report = combine_segmentations([native_a, native_b], method="complementary", overlap_threshold=.5)
    assert combined_report["fits_qlivecell_label_capacity"]
    assert expected.max() <= MAX_CELL_LABEL + 1
    expected = expected.astype(np.uint16)
    isolated, _ = workflow(source, tmp_path / "multisource", left, first, SPACING,
                           mode="combined", second=(right, second))
    singleton, _ = workflow(source, tmp_path / "singleton", left, first, SPACING, mode="singleton")
    np.testing.assert_array_equal(native_a, singleton, strict=True)
    np.testing.assert_array_equal(expected, isolated, strict=True)

    destination = tmp_path / "imported"
    importer = cellSegTrack(source, str(destination), calibration={"voxel_size_um": SPACING})
    importer.import_segmentation(expected, label_scope="stack", axes="ZYX")
    reopened = cellSegTrack(source, str(destination))
    reopened.load()
    assert reopened._seg_args["model"] is None
    np.testing.assert_array_equal(np.load(destination / "0.npy"), expected, strict=True)


def test_analysis_channel_is_independent_of_segmentation_channel(tmp_path):
    sections, image = observations()
    uniform = np.full_like(image, 30)
    source = tmp_path / "two-channels.ome.tif"
    tifffile.imwrite(source, np.stack((uniform, image), axis=1), ome=True,
                     photometric="minisblack", metadata={"axes": "ZCYX"})
    options = dict(SETTINGS["geometric"], near_th_cellbarriers=0, min_cell_planes=2)
    result = associate_z_sections(sections, image, voxel_size_um=SPACING, concatenation3D_args=options)
    other = associate_z_sections(sections, uniform, voxel_size_um=SPACING, concatenation3D_args=options)
    public, _ = workflow(source, tmp_path / "channel-1", sections, options, SPACING, analysis_channel=1)
    np.testing.assert_array_equal(result, public, strict=True)
    assert result[2, 3, 3] == 0 and other[2, 3, 3] > 0


def test_weighted_centroid_uses_native_intensities_and_zero_fallback():
    sections = np.zeros((2, 4, 10), dtype=np.int16)
    sections[:, 2, 2:8] = 1
    signal = np.zeros_like(sections, dtype=np.float32)
    signal[0, 2, 2] = 30
    signal[1, 2, 7] = 30
    settings = dict(distance_th=2., distance_th_units="px", correction_method=None)
    weighted = associate_z_sections(sections, signal, concatenation3D_args=settings)
    geometric = associate_z_sections(sections, concatenation3D_args=dict(settings, centroid_method="geometric"))
    zero = associate_z_sections(sections, np.zeros_like(signal), concatenation3D_args=settings)
    assert weighted.max() == 2 and geometric.max() == 1
    np.testing.assert_array_equal(zero, geometric, strict=True)


def test_sparse_coordinate_capacity():
    section = np.zeros((1, 1, 65537), dtype=np.uint8)
    with pytest.raises(ValueError, match="coordinate capacity"):
        associate_z_sections(section, concatenation3D_args=dict(do_3Dconcatenation=False))


def test_legacy_centroid_tie_depends_on_plane_local_label_order():
    sections = np.zeros((2, 4, 9), dtype=np.int16)
    sections[0, 2, 2] = 4
    sections[0, 2, 6] = 8
    sections[1, 2, 2:7] = 17
    renamed = sections.copy()
    renamed[0, 2, 2] = 8
    renamed[0, 2, 6] = 4
    options = dict(centroid_method="geometric", distance_th=3., distance_th_units="px", correction_method=None)
    original = associate_z_sections(sections, concatenation3D_args=options)
    reordered = associate_z_sections(renamed, concatenation3D_args=options)
    assert original[1, 2, 4] == original[0, 2, 2] != original[0, 2, 6]
    assert reordered[1, 2, 4] == reordered[0, 2, 6] != reordered[0, 2, 2]
    for metric in ("iou", "relative"):
        args = dict(association_method="reciprocal_overlap", overlap_metric=metric,
                    overlap_threshold=.1, correction_method=None)
        native = associate_z_sections(sections, concatenation3D_args=args)
        assert native[1, 2, 4] > 0 and native[1, 2, 4] not in native[0]


def test_do_not_compact_stored_ids_after_deleting_a_short_object():
    sections = np.zeros((2, 4, 9), dtype=np.int16)
    sections[0, 2, 2] = 1
    sections[:, 2, 6] = 2
    args = dict(association_method="reciprocal_overlap", overlap_threshold=.5,
                correction_method=None, min_cell_planes=2)
    native, report = associate_z_sections(sections, concatenation3D_args=args, return_report=True)
    assert list(np.unique(native)) == [0, 2]
    assert report["section_to_output"] == [{1: 0, 2: 2}, {2: 2}]


def test_geometry_only_uses_a_broadcast_scalar():
    sections, _ = observations()
    options = dict(SETTINGS["hybrid"], distance_th_units="px", correction_method=None)

    with patch.object(tools, "assign_labels_hybrid_hungarian", wraps=tools.assign_labels_hybrid_hungarian) as associate:
        associate_z_sections(sections, concatenation3D_args=options)
    signal = associate.call_args.args[0]
    assert signal.shape == sections.shape and signal.strides == (0, 0, 0)
    assert not signal.flags.writeable and signal.base.size == 1


def test_weighted_hybrid_uses_fluorescence_without_valley():
    sections = np.zeros((2, 4, 10), dtype=np.int16)
    sections[:, 2, 2:8] = 1
    signal = np.zeros_like(sections, dtype=np.float32)
    signal[0, 2, 2] = 30
    signal[1, 2, 7] = 30
    options = dict(SETTINGS["hybrid"], distance_th=2., distance_th_units="px", correction_method=None)
    weighted = dict(options, centroid_method="weighted")
    with pytest.raises(ValueError, match="analysis_image is required"):
        associate_z_sections(sections, concatenation3D_args=weighted)
    geometric = associate_z_sections(sections, concatenation3D_args=options)
    result = associate_z_sections(sections, signal, concatenation3D_args=weighted)
    assert geometric.max() == 1 and result.max() == 2


@pytest.mark.parametrize("options", [dict(SETTINGS["iou"]), dict(SETTINGS["hybrid"], distance_th_units="px")])
def test_closest_needs_calibration_independent_of_association(options):
    sections, image = observations()
    options = dict(options, barrier_section_policy="closest")
    with pytest.raises(ValueError, match="calibrated native Y and X"):
        associate_z_sections(sections, image, concatenation3D_args=options)
    assert associate_z_sections(sections, image, voxel_size_um=(None, .4, .8), concatenation3D_args=options).any()
    assert associate_z_sections(sections, concatenation3D_args=dict(options, correction_method=None)).any()


def restoration_fixture():
    sections = np.zeros((5, 14, 16), dtype=np.uint64)
    external_ids = [2**64 - 17, 7, 91, 23, 400000]
    for z, number in enumerate(external_ids):
        start = 4 if z < 3 else 5
        sections[z, 4:8, start:start+4] = number
    image = (sections > 0) * np.array([35, 80, 2, 80, 35], dtype=np.uint16)[:, None, None]
    return sections, image, external_ids


@pytest.mark.parametrize("method", SETTINGS)
@pytest.mark.parametrize("minimum", [0, 3])
def test_stored_mapping_after_restoration_and_filter(method, minimum):
    sections, image, ids = restoration_fixture()
    config = dict(SETTINGS[method], near_th_cellbarriers=0, min_cell_planes=minimum)
    removed, removed_report = associate_z_sections(sections, image, voxel_size_um=SPACING,
                                                  concatenation3D_args=config, return_report=True)
    config["barrier_section_policy"] = "closest"
    native, report = associate_z_sections(sections, image, voxel_size_um=SPACING,
                                         concatenation3D_args=config, return_report=True)
    expected = [{number: 1 if z < 3 else (0 if minimum else 2)} for z, number in enumerate(ids)]
    assert report == dict(input_sections=5, retained_sections=3 if minimum else 5,
                          removed_sections=2 if minimum else 0, section_to_output=expected)
    assert removed_report["section_to_output"][2] == {ids[2]: 0}
    assert bool(removed.any()) == (minimum == 0)
    assert np.count_nonzero(native) == (48 if minimum else 80)
    check_geometry(sections, native, report)


def test_minimum_planes_can_still_remove_restored_section():
    sections, image, ids = restoration_fixture()
    config = dict(SETTINGS["hybrid"], near_th_cellbarriers=0, min_cell_planes=4, barrier_section_policy="closest")
    native, report = associate_z_sections(sections, image, voxel_size_um=SPACING,
                                         concatenation3D_args=config, return_report=True)
    assert not native.any() and report["section_to_output"] == [{number: 0} for number in ids]
    assert report["input_sections"] == report["removed_sections"] == 5


@pytest.mark.parametrize("active", [False, True])
def test_last_supported_lateral_coordinate(active):
    sections = np.zeros((1, 1, 65536), dtype=np.uint16)
    sections[0, 0, -1] = 48
    options = dict(do_3Dconcatenation=active, correction_method=None, centroid_method="geometric")
    result, report = associate_z_sections(sections, concatenation3D_args=options, return_report=True)
    assert result[0, 0, -1] == 1 and np.count_nonzero(result) == 1
    assert report["section_to_output"] == [{48: 1}]


def test_shared_writer_remains_available_to_high_level_workflow():
    from qlivecell.celltrack.celltrack import _native_source_raster as workflow_writer
    from qlivecell.celltrack.core.tools.cell_tools import _native_source_raster

    assert workflow_writer is _native_source_raster
