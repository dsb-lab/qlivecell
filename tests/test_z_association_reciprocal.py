"""Reciprocal projected overlap uses native sparse geometry and fixed correction passes."""

import json
from unittest.mock import Mock

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core import dataclasses as storage
from qlivecell.celltrack.core.segmentation import segmentation_tools as tools
from qlivecell.celltrack.core.segmentation.segmentation import (
    check_and_fill_concatenation3D_args, resolve_concatenation_distance,
)
from qlivecell.celltrack.core.tools.cell_tools import extract_plane_masks
from qlivecell.celltrack.core.tools.ct_tools import compute_labels_stack


def options(metric="iou", threshold=.3, correction=None):
    return dict(association_method="reciprocal_overlap", overlap_metric=metric,
                overlap_threshold=threshold, correction_method=correction)


def observation(planes):
    sections = np.zeros((len(planes), 6, 12), dtype=np.uint16)
    for z, plane in enumerate(planes):
        for number, positions in enumerate(plane, start=1):
            sections[z].flat[list(positions)] = number
    masks = [extract_plane_masks(plane)[0] for plane in sections]
    return sections, [plane.copy() for plane in masks], masks


@pytest.mark.parametrize("metric", ["iou", "relative"])
@pytest.mark.parametrize("case,planes,expected", [
    ("identical", [[(13, 14), (26, 28)], [(13, 14), (26, 28)]], [[0, 1], [0, 1]]),
    ("disconnected", [[(13, 17, 27)], [(13, 17, 27)]], [[0], [0]]),
    ("zero", [[(13, 14)], [(15, 16)]], [[0], [1]]),
    ("missing", [[(13, 14)], [], [(13, 14)]], [[0], [], [1]]),
    ("empty", [[], [], []], [[], [], []]),
    ("competing", [[(13, 14, 15, 16), (18, 19, 20, 21)],
                   [(13, 14, 15, 18), (16, 25, 26, 27)]], [[0, 1], [0, 2]]),
    ("row-tie", [[(13, 14, 15, 16)], [(13, 14), (15, 16)]], [[0], [1, 2]]),
    ("column-tie", [[(13, 14), (15, 16)], [(13, 14, 15, 16)]], [[0, 1], [2]]),
    ("reversed-local-ids", [[(13, 14), (27, 28)], [(27, 28), (13, 14)]], [[0, 1], [1, 0]]),
])
def test_sparse_links_preserve_planes_and_use_unique_reciprocal_best(metric, case, planes, expected):
    sections, outlines, masks = observation(planes)
    original = sections.copy()
    saved_masks = [plane.copy() for plane in masks]
    args = check_and_fill_concatenation3D_args(options(metric, threshold=0))
    result = tools.concatenate_to_3D(sections, outlines, masks, args, None, None)
    assert result == expected, case
    np.testing.assert_array_equal(sections, original, strict=True)
    assert all(mask is original for plane, saved in zip(masks, saved_masks) for mask, original in zip(plane, saved))


@pytest.mark.parametrize("metric,exact", [("iou", 1/3), ("relative", .5)])
def test_partial_overlap_at_exact_inclusive_threshold(metric, exact):
    sections, outlines, masks = observation([[(13, 14, 15, 16)], [(15, 16, 17, 18)]])
    for threshold, expected in ((exact, [[0], [0]]), (np.nextafter(exact, 1.), [[0], [1]])):
        args = check_and_fill_concatenation3D_args(options(metric, threshold=threshold))
        assert tools.concatenate_to_3D(sections, outlines, masks, args, None, None) == expected


def test_contained_cap_and_hole_are_counted_on_the_acquired_grid():
    ring = (13, 14, 15, 25, 27, 37, 38, 39)
    sections, outlines, masks = observation([[ring], [(14, 26)]])
    # The hole and the cap's site in the rim yield one common pixel.
    for metric, expected in (("iou", [[0], [1]]), ("relative", [[0], [0]])):
        args = check_and_fill_concatenation3D_args(options(metric, threshold=.5))
        assert tools.concatenate_to_3D(sections, outlines, masks, args, None, None) == expected
    sections, outlines, masks = observation([[ring], [(13, 14)]])
    for metric, expected in (("iou", [[0], [1]]), ("relative", [[0], [0]])):
        args = check_and_fill_concatenation3D_args(options(metric, threshold=.5))
        assert tools.concatenate_to_3D(sections, outlines, masks, args, None, None) == expected


@pytest.mark.parametrize("metric", ["iou", "relative"])
def test_tapered_ellipsoid_has_one_id_and_anisotropic_spacing_does_not_change_links(metric):
    z, y, x = np.ogrid[-2:3, -6:7, -6:7]
    fixture = ((z/2.1)**2 + (y/5)**2 + (x/4)**2 <= 1).astype(np.uint16)
    masks = [extract_plane_masks(plane)[0] for plane in fixture]
    args = check_and_fill_concatenation3D_args(options(metric, threshold=.08))
    for spacing in ((None, None, None), (3.4, .45, .90)):
        distance = resolve_concatenation_distance(args, spacing, len(fixture))
        assert distance == (None, None)
        assert tools.concatenate_to_3D(fixture, [plane.copy() for plane in masks], masks, args, *distance) == [[0]] * 5


@pytest.mark.parametrize("metric", [None, "dice", [], 0])
def test_only_supported_overlap_metric_names_are_active(metric):
    with pytest.raises(ValueError, match="overlap_metric"):
        check_and_fill_concatenation3D_args(options(metric))
    args = check_and_fill_concatenation3D_args(dict(overlap_metric=metric, overlap_threshold="unused"))
    assert args["overlap_metric"] is metric
    assert args["overlap_threshold"] == "unused"


@pytest.mark.parametrize("threshold", [None, False, np.bool_(True), np.nan, np.inf, -.1, 1.01, "0.3", np.array(.3)])
def test_overlap_threshold_is_explicit_and_bounded(threshold):
    with pytest.raises(ValueError, match="overlap_threshold"):
        check_and_fill_concatenation3D_args(options(threshold=threshold))
    args = check_and_fill_concatenation3D_args(dict(options(threshold=threshold), do_3Dconcatenation=False))
    assert args["overlap_threshold"] is threshold


def test_omitted_threshold_is_required_and_iou_is_the_default():
    with pytest.raises(ValueError, match="overlap_threshold"):
        check_and_fill_concatenation3D_args(dict(association_method="reciprocal_overlap"))
    args = check_and_fill_concatenation3D_args(dict(association_method="reciprocal_overlap", overlap_threshold=np.float32(.5)))
    assert args["overlap_metric"] == "iou" and args["overlap_threshold"] == .5
    assert type(args["overlap_threshold"]) is float
    assert "overlap_metric" not in check_and_fill_concatenation3D_args({})
    with pytest.raises(ValueError, match="Unknown 3D concatenation argument"):
        check_and_fill_concatenation3D_args(dict(do_3Dconcatenation=False, overlap_metrik="iou"))


@pytest.mark.parametrize("passes", [1, 3, 5])
@pytest.mark.parametrize("metric,valley_relative", [("iou", True), ("relative", False)])
def test_valley_reuses_overlap_association_for_every_pass(monkeypatch, passes, metric, valley_relative):
    image, outlines, masks = observation([[(13, 14, 25, 26)], [(13, 14, 25, 26)], [(13, 14, 25, 26)]])
    image[[0, 2]] *= 10
    args = check_and_fill_concatenation3D_args(dict(options(metric, correction="valley"),
                                                     correction_passes=passes, relative_overlap=valley_relative))
    overlap = Mock(wraps=tools.assign_labels_reciprocal_overlap)
    correction = Mock(wraps=tools.separate_concatenated_cells)
    monkeypatch.setattr(tools, "assign_labels_reciprocal_overlap", overlap)
    monkeypatch.setattr(tools, "separate_concatenated_cells", correction)
    monkeypatch.setattr(tools, "assign_labels", Mock(side_effect=AssertionError("centroid pathway")))
    assert tools.concatenate_to_3D(image, outlines, masks, args, None, None) == [[0], [], [1]]
    assert correction.call_count == passes and overlap.call_count == passes + 1
    assert all(call.args[-1]["relative_overlap"] is valley_relative for call in correction.call_args_list)
    assert all(call.kwargs["overlap_metric"] == metric for call in overlap.call_args_list)


def test_minimum_planes_filters_after_no_correction(monkeypatch):
    image, outlines, masks = observation([[(13, 14), (47, 48)], [(13, 14)], []])
    args = check_and_fill_concatenation3D_args(dict(options(), correction_passes="unused", min_cell_planes=2))
    monkeypatch.setattr(tools, "separate_concatenated_cells", Mock(side_effect=AssertionError("correction")))
    assert tools.concatenate_to_3D(image, outlines, masks, args, None, None) == [[0], [0], []]
    assert [len(plane) for plane in masks] == [1, 1, 0]


def segment_plane(image):
    return (image[0] > 0).astype(np.uint16)


def config(mode, settings):
    source = dict(method="custom2D", model=segment_plane, input_channels=[0])
    if mode == "dictionary":
        return dict(segmentation_args=source, concatenation3D_args=settings)
    sources = [dict(source, name="first", concatenation3D_args=settings)]
    if mode == "singleton":
        return dict(segmentation_args=sources)
    sources.append(dict(source, name="second", concatenation3D_args={"distance_th_units": "px"}))
    operations = [dict(method="complementary", inputs=["first", "second"], output="joined", overlap_threshold=.5),
                  dict(method="complementary", inputs=["joined", "first"], output="final", overlap_threshold=.5)]
    return dict(segmentation_args=sources, combined_segmentation_args=operations)


@pytest.fixture
def acquisition(tmp_path):
    stack = np.zeros((2, 3, 13, 15), np.uint16)
    stack[0, :, 3:6, 4:8] = 15
    stack[1, :, 3:6, 5:9] = 15
    source = tmp_path / "source.ome.tif"
    tifffile.imwrite(source, stack, ome=True, photometric="minisblack", metadata={"axes": "TZYX"})
    return source, stack


@pytest.mark.parametrize("mode", ["dictionary", "singleton", "combined"])
@pytest.mark.parametrize("metric", ["iou", "relative"])
def test_public_workflows_ignore_centroid_settings_track_and_reopen(monkeypatch, acquisition, tmp_path, mode, metric):
    source, stack = acquisition
    original = source.read_bytes()
    out = tmp_path / "results"
    settings = dict(options(metric), centroid_method="unused", distance_th=0, distance_th_units="unused")
    overlap = Mock(wraps=tools.assign_labels_reciprocal_overlap)
    monkeypatch.setattr(tools, "assign_labels_reciprocal_overlap", overlap)
    tracker = cellSegTrack(source, str(out), tracking_args={"distance_th_units": "px", "z_th_units": "planes"}, **config(mode, settings))
    assert tuple(tracker.calibration["voxel_size_um"]) == (None, None, None)
    tracker.segment()
    assert overlap.call_count == 2
    tracker.track()
    saved = np.stack([np.load(out / f"{t}.npy") for t in (0, 1)])
    np.testing.assert_array_equal(saved > 0, stack > 0, strict=True)
    assert list(np.unique(saved)) == [0, 1]
    metadata = (out / "metadata.json").read_bytes()
    args = json.loads(metadata)["args"]["conc3D_args"]
    if mode == "combined":
        assert args == {}
    else:
        assert all(args[name] == value for name, value in settings.items())
    reopened = cellSegTrack(source, str(out))
    reopened.load()
    assert reopened._seg_args["model"] is None
    assert reopened.metadata.args["conc3D_args"] == args
    np.testing.assert_array_equal(
        compute_labels_stack(np.zeros_like(saved), reopened.jitcells, validate_geometry=True), saved, strict=True,
    )
    assert source.read_bytes() == original
    assert (out / "metadata.json").read_bytes() == metadata


@pytest.mark.parametrize("mode", ["dictionary", "singleton", "combined"])
def test_public_config_rejects_missing_active_overlap_threshold(acquisition, tmp_path, mode):
    source, _ = acquisition
    settings = dict(association_method="reciprocal_overlap", correction_method=None)
    with pytest.raises(ValueError, match="overlap_threshold"):
        cellSegTrack(source, str(tmp_path / "invalid"), **config(mode, settings))


def test_capacity_check_uses_native_ids_before_writing(monkeypatch, tmp_path):
    volume = np.zeros((3, 13, 15), np.uint16)
    volume[0, 3:6, 4:8] = volume[2, 3:6, 4:8] = 10
    source = tmp_path / "gap.ome.tif"
    tifffile.imwrite(source, volume, ome=True, photometric="minisblack", metadata={"axes": "ZYX"})
    accepted = tmp_path / "accepted"
    monkeypatch.setattr(storage, "MAX_CELL_LABEL", 1)
    cellSegTrack(source, str(accepted), **config("dictionary", options())).segment()
    assert list(np.unique(np.load(accepted / "0.npy"))) == [0, 1, 2]
    rejected = tmp_path / "rejected"
    monkeypatch.setattr(storage, "MAX_CELL_LABEL", 0)
    tracker = cellSegTrack(source, str(rejected), **config("dictionary", options()))
    with pytest.raises(OverflowError, match="Maximum cell label capacity exceeded"):
        tracker.segment()
    assert not list(rejected.glob("*.npy"))
    assert not (rejected / "metadata.json").exists()
