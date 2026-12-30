"""Deferred barrier restoration preserves the final association of retained sections."""

import json
from unittest.mock import Mock

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.celltrack import _native_source_raster
from qlivecell.celltrack.core.segmentation import segmentation_tools as tools
from qlivecell.celltrack.core.segmentation.segmentation import (
    check_and_fill_concatenation3D_args, resolve_concatenation_distance,
)
from qlivecell.celltrack.core.tools.cell_tools import extract_plane_masks, outline_from_mask_nb
from qlivecell.celltrack.core.tools.ct_tools import compute_labels_stack


METHODS = {
    "weighted": dict(centroid_method="weighted"),
    "geometric": dict(centroid_method="geometric"),
    "iou": dict(association_method="reciprocal_overlap", overlap_metric="iou", overlap_threshold=.04),
    "relative": dict(association_method="reciprocal_overlap", overlap_metric="relative", overlap_threshold=.13),
    "hybrid": dict(association_method="hybrid_hungarian"),
}
SPACING = (2., .9, .7)


def one_point(x, y=0):
    return np.array([[x, y]], dtype=np.uint16)


@pytest.mark.parametrize("control", ["restored", "same", "tie", "occupied", "missing", "duplicate", "no_fallback"])
def test_immutable_proposal_rules(control):
    masks = [[one_point(2)], [], [one_point(8)]]
    labels = [[0], [], [1]]
    if control in ("occupied", "no_fallback"):
        masks[1].append(one_point(10))
        labels[1].append(0)
    if control == "same":
        labels[2][0] = 0
    outlines = [row.copy() for row in masks]
    mask = one_point(5 if control == "tie" else 3)
    outline = mask.copy()
    below, above = (0, id(masks[0][0])), (2, id(masks[2][0]))
    if control == "missing":
        above = None
    sections = [(1, mask, outline, below, above)]
    if control == "duplicate":
        sections.append((1, one_point(4), one_point(4), below, above))
    before = [row.copy() for row in labels]

    tools._restore_barrier_sections(labels, outlines, masks, sections, (1., 1.))
    if control == "restored":
        assert labels == [[0], [0], [1]]
        assert masks[1][0] is mask and outlines[1][0] is outline
    else:
        assert labels == before
    if control == "duplicate":
        tools._restore_barrier_sections(labels, outlines, masks, sections[::-1], (1., 1.))
        assert labels == before


def test_original_outline_and_sparse_geometry_survive_restoration():
    masks = [[one_point(3)], [], [one_point(9)]]
    labels = [[0], [], [1]]
    outlines = [row.copy() for row in masks]
    coordinates = np.array([[2, 1], [4, 1], [2, 3], [4, 3]], dtype=np.uint16)
    outline = coordinates.copy()
    section = (1, coordinates, outline, (0, id(masks[0][0])), (2, id(masks[2][0])))
    tools._restore_barrier_sections(labels, outlines, masks, [section], (1., 1.))
    assert masks[1][0] is coordinates and outlines[1][0] is outline
    raster = _native_source_raster((3, 5, 11), masks, labels)
    assert np.count_nonzero(raster[1]) == 4
    assert raster[1, 2, 3] == 0


@pytest.mark.parametrize("spacing,owner", [((1., 1.), 1), ((1.9, .45), 0)])
def test_native_anisotropy_can_reverse_owner(spacing, owner):
    masks = [[one_point(3)], [], [one_point(1, 2)]]
    labels = [[0], [], [1]]
    outlines = [row.copy() for row in masks]
    mask = one_point(0)
    sections = [(1, mask, mask.copy(), (0, id(masks[0][0])), (2, id(masks[2][0])))]
    tools._restore_barrier_sections(labels, outlines, masks, sections, spacing)
    assert labels[1] == [owner]


def small_valley():
    sections = np.zeros((5, 14, 16), dtype=np.uint16)
    sections[:3, 4:8, 4:8] = 1
    sections[3:, 4:8, 5:9] = 1
    image = sections * np.array([35, 80, 2, 80, 35], dtype=np.uint16)[:, None, None]
    return image, sections


def cross_z(image, sections, options, spacing=SPACING):
    masks = [extract_plane_masks(plane)[0] for plane in sections]
    outlines = [[outline_from_mask_nb(mask) for mask in row] for row in masks]
    args = check_and_fill_concatenation3D_args(options)
    distance = resolve_concatenation_distance(args, spacing, len(image))
    labels = tools.concatenate_to_3D(image, outlines, masks, args, *distance, voxel_size=spacing)
    raster = _native_source_raster(sections.shape, masks, labels)
    return raster, labels


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("passes", [1, 2, 4])
def test_real_pass_counts_and_exact_original_identity(method, passes, monkeypatch):
    image, sections = small_valley()
    image.flags.writeable = False
    sections.flags.writeable = False
    options = dict(METHODS[method], correction_passes=passes, overlap_gradient_th=.3, near_th_cellbarriers=0)
    before, previous_labels = cross_z(image, sections, options)
    method_name = {"weighted": "assign_labels", "geometric": "assign_labels", "iou": "assign_labels_reciprocal_overlap",
                   "relative": "assign_labels_reciprocal_overlap", "hybrid": "assign_labels_hybrid_hungarian"}[method]
    associate = Mock(wraps=getattr(tools, method_name))
    correct = Mock(wraps=tools.separate_concatenated_cells)
    monkeypatch.setattr(tools, method_name, associate)
    monkeypatch.setattr(tools, "separate_concatenated_cells", correct)
    after, labels = cross_z(image, sections, dict(options, barrier_section_policy="closest"))
    assert associate.call_count == passes + 1 and correct.call_count == passes
    assert previous_labels[2] == []
    np.testing.assert_array_equal(before[before > 0], after[before > 0])
    np.testing.assert_array_equal(after > 0, sections > 0)
    assert after[1, 5, 5] == after[2, 5, 5] != after[3, 5, 5]
    assert all(len(plane) == len(set(plane)) for plane in labels)


def test_minimum_planes_runs_after_restoration():
    image, sections = small_valley()
    options = dict(METHODS["geometric"], near_th_cellbarriers=0, min_cell_planes=3)
    before, _ = cross_z(image, sections, options)
    restored, labels = cross_z(image, sections, dict(options, barrier_section_policy="closest"))
    assert not before.any()
    assert labels == [[0], [0], [0], [], []]
    assert np.count_nonzero(restored) == 48


def test_reassociation_can_bypass_removed_barrier_before_restoration():
    sections = np.zeros((5, 14, 16), dtype=np.uint16)
    sections[:2, 4:7, 4:9] = 1
    sections[2, 4:7, 4:7] = 1
    sections[2, 4:7, 7:10] = 2
    sections[3:, 4:7, 3:9] = 1
    image = np.where(sections > 0, 40, 0).astype(np.uint16)
    image[2] //= 20
    for method in ("weighted", "geometric", "iou", "relative"):
        options = dict(METHODS[method], correction_passes=1, near_th_cellbarriers=0, overlap_gradient_th=.30)
        before, _ = cross_z(image, sections, options)
        after, _ = cross_z(image, sections, dict(options, barrier_section_policy="closest"))
        assert before[1, 5, 5] == before[3, 5, 5] > 0 and not before[2, 5, 5]
        np.testing.assert_array_equal(before, after)


def test_later_removal_does_not_replace_original_anchor(monkeypatch):
    sections = np.zeros((6, 14, 16), dtype=np.uint16)
    sections[:, 4:8, 4:8] = 1
    monkeypatch.setattr(tools, "detect_cell_barriers", Mock(side_effect=[[[2]], [[1], []]]))
    after, _ = cross_z(sections, sections, dict(METHODS["geometric"], barrier_section_policy="closest"))
    assert not after[1:3].any()
    assert after[0].any() and np.all(after[3:, 5, 5] > 0)


@pytest.mark.parametrize("bad", [None, "other", True, 0, ["closest"]])
def test_active_policy_validation(bad):
    with pytest.raises(ValueError, match="barrier_section_policy"):
        check_and_fill_concatenation3D_args(dict(barrier_section_policy=bad))
    for options in (dict(do_3Dconcatenation=False), dict(correction_method=None)):
        args = check_and_fill_concatenation3D_args(dict(options, barrier_section_policy=bad))
        assert args["barrier_section_policy"] is bad


@pytest.mark.parametrize("setting", [dict(METHODS["iou"]), dict(METHODS["hybrid"], distance_th_units="px"),
                                     dict(METHODS["weighted"], distance_th_units="px")])
@pytest.mark.parametrize("spacing", [(None, .8, None), (None, .8, 0.), (None, np.inf, .6), (None, True, .6)])
def test_active_restoration_requires_lateral_calibration_even_without_um_association(setting, spacing):
    opts = check_and_fill_concatenation3D_args(dict(setting, barrier_section_policy="closest"))
    with pytest.raises(ValueError, match="barrier_section_policy"):
        resolve_concatenation_distance(opts, spacing, 5)
    assert resolve_concatenation_distance(opts, (None, .8, .6), 5)


def segment_plane(channels):
    return channels[0]


def no_detection(channels):
    return np.zeros_like(channels[0])


def workflow(mode, options, model=segment_plane):
    source = dict(method="custom2D", model=model, input_channels=[1])
    if mode == "dictionary":
        return dict(segmentation_args=source, concatenation3D_args=options)
    sources = [dict(source, name="first", concatenation3D_args=options)]
    if mode == "singleton":
        return dict(segmentation_args=sources)
    sources.append(dict(source, name="second", model=no_detection, concatenation3D_args=dict(distance_th_units="px")))
    return dict(segmentation_args=sources, combined_segmentation_args=[
        dict(method="complementary", inputs=["first", "second"], output="joined", overlap_threshold=.5)])


@pytest.fixture
def acquisition(tmp_path):
    image, sections = small_valley()
    observation = np.stack((image, sections), axis=1)
    native = np.stack((observation, observation))
    path = tmp_path / "source.ome.tif"
    tifffile.imwrite(path, native, ome=True, photometric="minisblack", metadata={"axes": "TZCYX"})
    return path, sections


@pytest.mark.parametrize("mode", ["dictionary", "singleton", "combined"])
def test_default_and_explicit_removal_save_identical_bytes(tmp_path, acquisition, mode):
    path, _ = acquisition
    cases = []
    for name, options in (("default", {}), ("explicit", dict(barrier_section_policy="remove"))):
        save = tmp_path / name
        cfg = workflow(mode, dict(options, distance_th_units="px"))
        cellSegTrack(path, str(save), analysis_channel=0, **cfg).segment()
        cases.append([(save / file).read_bytes() for file in ("0.npy", "1.npy", "metadata.json")])
    assert cases[0] == cases[1]


@pytest.mark.parametrize("mode", ["dictionary", "singleton", "combined"])
def test_public_restoration_tracks_and_reopens(tmp_path, acquisition, mode):
    path, expected = acquisition
    original = path.read_bytes()
    save = tmp_path / "restored"
    options = dict(METHODS["iou"], barrier_section_policy="closest", near_th_cellbarriers=0)
    cst = cellSegTrack(path, str(save), analysis_channel=0, calibration={"voxel_size_um": SPACING},
                       tracking_args=dict(distance_th_units="px", z_th_units="planes"), **workflow(mode, options))
    cst.segment()
    native = np.stack([np.load(save / f"{t}.npy") for t in (0, 1)])
    np.testing.assert_array_equal(native > 0, np.stack((expected > 0, expected > 0)))
    assert len(np.unique(native[native > 0])) == 2
    metadata = json.loads((save / "metadata.json").read_bytes())["args"]["conc3D_args"]
    assert metadata == {} if mode == "combined" else metadata["barrier_section_policy"] == "closest"
    cst.track()
    saved = np.stack([np.load(save / f"{t}.npy") for t in (0, 1)])
    np.testing.assert_array_equal(saved, native, strict=True)
    reopened = cellSegTrack(path, str(save))
    reopened.load()
    assert reopened._seg_args["model"] is None
    np.testing.assert_array_equal(compute_labels_stack(np.zeros_like(saved), reopened.jitcells, validate_geometry=True), saved, strict=True)
    assert path.read_bytes() == original


@pytest.mark.parametrize("mode", ["dictionary", "singleton", "combined"])
def test_public_calibration_error_precedes_inference(tmp_path, acquisition, mode):
    path, _ = acquisition
    model = Mock(side_effect=AssertionError("model was called"))
    with pytest.raises(ValueError, match="calibrated native Y and X"):
        cst = cellSegTrack(path, str(tmp_path / "missing"), analysis_channel=0,
                           **workflow(mode, dict(METHODS["relative"], barrier_section_policy="closest"), model))
        cst.segment()
    model.assert_not_called()


@pytest.mark.parametrize("options", [dict(do_3Dconcatenation=False), dict(correction_method=None)])
def test_inactive_policy_needs_no_lateral_calibration(tmp_path, acquisition, options):
    path, expected = acquisition
    save = tmp_path / "inactive"
    opts = dict(METHODS["iou"], barrier_section_policy="closest", **options)
    cellSegTrack(path, str(save), analysis_channel=0, **workflow("dictionary", opts)).segment()
    np.testing.assert_array_equal(np.load(save / "0.npy") > 0, expected > 0)


def test_native_3d_ignores_cross_z_restoration(tmp_path, acquisition):
    path, expected = acquisition
    save = tmp_path / "native"
    source = dict(method="custom3D", model=lambda stack: stack[:, 0], input_channels=[1])
    cellSegTrack(path, str(save), segmentation_args=source, analysis_channel=0,
                 concatenation3D_args=dict(barrier_section_policy="closest")).segment()
    np.testing.assert_array_equal(np.load(save / "0.npy"), expected)
