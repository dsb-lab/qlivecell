"""Hybrid distance–Dice matching, correction dispatch and public workflow coverage."""

import json
from unittest.mock import Mock

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.segmentation import segmentation_tools as tools
from qlivecell.celltrack.core.segmentation.segmentation import (
    check_and_fill_concatenation3D_args, resolve_concatenation_distance,
)
from qlivecell.celltrack.core.tools.cell_tools import extract_plane_masks
from qlivecell.celltrack.core.tools.ct_tools import compute_labels_stack


def options(**kwargs):
    return dict({"association_method": "hybrid_hungarian", "correction_method": None}, **kwargs)


def geometry(sections):
    masks = [extract_plane_masks(plane)[0] for plane in sections]
    return [plane.copy() for plane in masks], masks


def points(planes):
    sections = np.zeros((len(planes), 15, 17), dtype=np.uint16)
    for index, plane in enumerate(planes):
        for number, (y, x) in enumerate(plane, start=1):
            sections[index, y, x] = number
    return sections


def link(sections, settings, spacing=(1., 1., 1.), image=None):
    args = check_and_fill_concatenation3D_args(settings)
    distance, scale = resolve_concatenation_distance(args, spacing, len(sections))
    outlines, masks = geometry(sections)
    native = sections if image is None else image
    labels = tools.concatenate_to_3D(native, outlines, masks, args, distance, scale)
    return labels, masks


def test_defaults_preserve_archived_operating_point_and_old_methods():
    hybrid = check_and_fill_concatenation3D_args(options())
    assert hybrid["centroid_method"] == "geometric"
    assert hybrid["distance_th"] == 5. and hybrid["distance_th_units"] == "um"
    assert hybrid["hybrid_distance_weight"] == .5 and hybrid["hybrid_score_threshold"] == .25
    other = check_and_fill_concatenation3D_args(dict(options(), association_method="centroid"))
    assert other["centroid_method"] == "weighted" and other["distance_th"] == 3.
    assert "hybrid_distance_weight" not in other and "hybrid_score_threshold" not in other
    with pytest.raises(ValueError, match="requires X and Y pixel sizes"):
        resolve_concatenation_distance(hybrid, (2., None, None), 3)


@pytest.mark.parametrize("name", ["hybrid_distance_weight", "hybrid_score_threshold"])
@pytest.mark.parametrize("value", [-.1, 1.01, np.inf, np.nan, True, np.bool_(False), "0.3", None])
def test_invalid_hybrid_numbers_are_rejected_only_when_active(name, value):
    with pytest.raises(ValueError, match=name):
        check_and_fill_concatenation3D_args(options(**{name: value}))
    assert check_and_fill_concatenation3D_args(options(do_3Dconcatenation=False, **{name: value}))[name] is value
    old = check_and_fill_concatenation3D_args(dict(association_method="centroid", **{name: value}))
    assert old[name] is value


@pytest.mark.parametrize("distance_weight", [0., .3, .5, 1.])
def test_score_contributions_and_hard_gate(distance_weight):
    scores = np.empty((1, 3))
    before = np.array([[0., 0.]])
    after = np.array([[0., 1.], [1., 0.], [0., 5.]])
    overlap = np.array([0, 0]), np.array([0, 2]), np.array([.4, 1.])
    tools._fill_hybrid_scores(scores, before, after, 5., (2., 1.), distance_weight, overlap)
    expected = [[distance_weight * .8 + (1. - distance_weight) * .4, distance_weight * .6, -1.]]
    np.testing.assert_array_equal(scores, expected, strict=True)


def test_strict_score_and_strict_distance_cutoffs_keep_unmatched_sections():
    sections = points([[(4, 4)], [(4, 6)]])
    assert link(sections, options(distance_th=4., hybrid_score_threshold=.25))[0] == [[0], [1]]
    assert link(sections, options(distance_th=4., hybrid_score_threshold=np.nextafter(.25, 0.)))[0] == [[0], [0]]
    assert link(sections, options(distance_th=2., hybrid_score_threshold=0.))[0] == [[0], [1]]
    assert link(sections, options(distance_th=np.nextafter(2., 3.), hybrid_score_threshold=0.))[0] == [[0], [0]]


def test_anisotropic_lateral_calibration_and_empty_planes():
    sections = points([[(4, 4)], [(4, 6)], [], [(4, 6)]])
    assert link(sections, options(distance_th=3.), (20., 2., .5))[0] == [[0], [0], [], [1]]
    assert link(sections, options(distance_th=3.), (20., .5, 2.))[0] == [[0], [1], [], [2]]
    assert link(sections, options(distance_th=3., distance_th_units="px"), (None, None, None))[0] == [[0], [1], [], [2]]


@pytest.mark.parametrize("scores,threshold,expected", [
    ([[.80, .70], [.75, .10]], .25, [[0, 1], [1, 0]]),
    ([[.90, .30], [.30, .10]], .25, [[0, 1], [0, 2]]),
    ([[.60, .60], [.60, .60]], .25, [[0, 1], [0, 1]]),
    ([[.25, .20], [.24, .25]], .25, [[0, 1], [2, 3]]),
])
def test_joint_optimum_unmatched_alternatives_and_fixed_order_ties(monkeypatch, scores, threshold, expected):
    sections = points([[(5, 5), (7, 5)], [(5, 6), (7, 6)]])

    def fill(array, *args):
        array[:] = scores

    monkeypatch.setattr(tools, "_fill_hybrid_scores", fill)
    for _ in range(2):
        assert link(sections, options(hybrid_score_threshold=threshold))[0] == expected


def test_centroid_choice_uses_native_fluorescence_and_zero_weight_fallback():
    sections = np.zeros((2, 15, 17), dtype=np.uint16)
    sections[0, 4, 3:8] = 1
    sections[1, 4, 3:8] = 1
    image = np.zeros_like(sections)
    image[0, 4, 3] = 100
    image[1, 4, 7] = 100
    settings = options(distance_th=3.)
    assert link(sections, settings, image=image)[0] == [[0], [0]]
    assert link(sections, dict(settings, centroid_method="weighted"), image=image)[0] == [[0], [1]]
    empty_signal = np.zeros_like(image)
    assert link(sections, dict(settings, centroid_method="weighted"), image=empty_signal)[0] == [[0], [0]]


def test_taper_holes_and_disconnected_pixels_are_preserved():
    z, y, x = np.ogrid[-2:3, -6:7, -6:7]
    sections = ((z/2.1)**2 + (y/5)**2 + (x/4)**2 <= 1).astype(np.uint16)
    sections[:, 6, 6] = 0
    sections[:, 1, 1] = 1
    expected = sections.copy()
    labels, masks = link(sections, options())
    assert labels == [[0]] * 5
    for z, plane in enumerate(masks):
        actual = np.zeros_like(sections[z])
        x, y = plane[0].T
        actual[y, x] = 1
        np.testing.assert_array_equal(actual, expected[z], strict=True)
    np.testing.assert_array_equal(sections, expected, strict=True)


@pytest.mark.parametrize("passes", [1, 2, 3])
def test_valley_reassociation_reuses_hybrid_and_final_minimum_filter(monkeypatch, passes):
    sections = np.zeros((3, 15, 17), dtype=np.uint16)
    sections[:, 4:7, 4:7] = 1
    image = sections.copy()
    image[0] *= 10
    image[2] *= 10
    associate = Mock(wraps=tools.assign_labels_hybrid_hungarian)
    correct = Mock(wraps=tools.separate_concatenated_cells)
    monkeypatch.setattr(tools, "assign_labels_hybrid_hungarian", associate)
    monkeypatch.setattr(tools, "separate_concatenated_cells", correct)
    labels, masks = link(sections, options(correction_method="valley", correction_passes=passes, min_cell_planes=2), image=image)
    assert correct.call_count == passes and associate.call_count == passes + 1
    assert labels == [[], [], []] and masks == [[], [], []]


def segment_plane(image):
    return (image[0] > 0).astype(np.uint16)


def config(mode, settings):
    source = dict(method="custom2D", model=segment_plane, input_channels=[0])
    if mode == "dictionary":
        return dict(segmentation_args=source, concatenation3D_args=settings)
    sources = [dict(source, name="first", concatenation3D_args=settings)]
    if mode == "singleton":
        return dict(segmentation_args=sources)
    second = dict(association_method="reciprocal_overlap", overlap_threshold=.2, correction_method=None)
    sources.append(dict(source, name="second", concatenation3D_args=second))
    operations = [dict(method="complementary", inputs=["first", "second"], output="joined", overlap_threshold=.5),
                  dict(method="complementary", inputs=["joined", "first"], output="final", overlap_threshold=.5)]
    return dict(segmentation_args=sources, combined_segmentation_args=operations)


@pytest.mark.parametrize("mode", ["dictionary", "singleton", "combined"])
@pytest.mark.parametrize("correction", [None, "valley"])
def test_public_workflows_preserve_masks_tracking_and_reopening(tmp_path, monkeypatch, mode, correction):
    stack = np.zeros((2, 3, 13, 15), np.uint16)
    stack[0, :, 3:6, 4:8] = 15
    stack[1, :, 3:6, 5:9] = 15
    source = tmp_path / "source.ome.tif"
    tifffile.imwrite(source, stack, ome=True, photometric="minisblack", metadata={"axes": "TZYX"})
    original = source.read_bytes()
    output = tmp_path / "results"
    settings = options(centroid_method="weighted", hybrid_distance_weight=.35, correction_method=correction)
    assign = Mock(wraps=tools.assign_labels_hybrid_hungarian)
    monkeypatch.setattr(tools, "assign_labels_hybrid_hungarian", assign)
    tracker = cellSegTrack(source, str(output), calibration={"voxel_size_um": (2.4, .65, .9)}, **config(mode, settings))
    tracker.segment()
    assert assign.call_count == (2 if correction is None else 6)
    tracker.track()
    rasters = np.stack([np.load(output / f"{t}.npy") for t in (0, 1)])
    np.testing.assert_array_equal(rasters > 0, stack > 0, strict=True)
    assert list(np.unique(rasters)) == [0, 1]
    metadata = (output / "metadata.json").read_bytes()
    recorded = json.loads(metadata)["args"]["conc3D_args"]
    if mode == "combined":
        assert recorded == {}
    else:
        assert all(recorded[key] == value for key, value in settings.items())
    reopened = cellSegTrack(source, str(output))
    reopened.load()
    assert reopened._seg_args["model"] is None
    assert reopened.metadata.args["conc3D_args"] == recorded
    np.testing.assert_array_equal(
        compute_labels_stack(np.zeros_like(rasters), reopened.jitcells, validate_geometry=True), rasters, strict=True,
    )
    assert source.read_bytes() == original
    assert (output / "metadata.json").read_bytes() == metadata
