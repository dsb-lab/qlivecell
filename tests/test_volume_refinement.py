import numpy as np
import pytest
from scipy import ndimage as ndi

from qlivecell import contract_volume_to_reference, refine_segmentation_to_reference
from qlivecell.celltrack.core.segmentation.refinement import _instance_bounds

from test_volume_contraction import full_grid


PHYSICAL = dict(voxel_spacing_um=(1.5, .5, .75), max_erosion_um=2.25, boundary_tolerance_um=0.)


@pytest.mark.parametrize("shape, options, error, message", [
    ((2, 3), {}, TypeError, "max_erosion_px"),
    ((2, 3), {"max_erosion_px": 0}, TypeError, "boundary_tolerance_px"),
    ((2, 3), {"max_erosion_px": 0, "boundary_tolerance_px": 0, "max_erosion_um": 0},
     ValueError, "Physical"),
    ((2, 3), {"max_erosion_px": 0, "boundary_tolerance_px": 0, "voxel_spacing_um": (1, 1, 1)},
     ValueError, "Physical"),
    ((2, 3), {"max_erosion_px": 0, "boundary_tolerance_px": 0, "border_margin_um": 1},
     ValueError, "Physical"),
    ((2, 3, 5), {}, TypeError, "voxel_spacing_um"),
    ((2, 3, 5), {"voxel_spacing_um": (1, 1, 1)}, TypeError, "max_erosion_um"),
    ((2, 3, 5), {"voxel_spacing_um": (1, 1, 1), "max_erosion_um": 0}, TypeError, "boundary_tolerance_um"),
    ((2, 3, 5), {**PHYSICAL, "max_erosion_px": 0}, ValueError, "Pixel"),
    ((2, 3, 5), {**PHYSICAL, "boundary_tolerance_px": 0}, ValueError, "Pixel"),
    ((2, 3, 5), {**PHYSICAL, "border_margin_px": 0, "border_margin_um": 0}, ValueError, "Pixel"),
    ((2, 3, 5), {**PHYSICAL, "voxel_spacing_um": (1, 0, 1)}, ValueError, "voxel_spacing_um"),
    ((2, 3, 5), {**PHYSICAL, "voxel_spacing_um": (True, 1, 1)}, TypeError, "voxel_spacing_um"),
    ((2, 3, 5), {**PHYSICAL, "max_erosion_um": True}, TypeError, "max_erosion_um"),
    ((2, 3, 5), {**PHYSICAL, "boundary_tolerance_um": np.inf}, ValueError, "boundary_tolerance_um"),
    ((2, 3, 5), {**PHYSICAL, "overlap_threshold": np.nan}, ValueError, "overlap_threshold"),
    ((2, 3, 5), {**PHYSICAL, "min_reference_coverage": 1.1}, ValueError, "min_reference_coverage"),
    ((2, 3, 5), {**PHYSICAL, "min_boundary_recall": -1}, ValueError, "min_boundary_recall"),
    ((2, 3, 5), {**PHYSICAL, "min_overlap_purity": True}, TypeError, "min_overlap_purity"),
    ((2, 3, 5, 6), PHYSICAL, ValueError, "three-dimensional"),
])
def test_dimension_specific_validation(shape, options, error, message):
    labels = np.zeros(shape, dtype=np.uint16)
    with pytest.raises(error, match=message):
        refine_segmentation_to_reference(labels, labels, **{"overlap_threshold": .5, **options})


@pytest.mark.parametrize("margin, error", [
    ((1, 2), ValueError), ((None, 1., 1., 1.), ValueError),
    (np.ones((3, 1)), ValueError), (np.array(1.), ValueError),
    ((None, -1, 1), ValueError), (np.inf, ValueError), (np.nan, ValueError),
    ((None, 1, np.inf), ValueError), ((None, 1, np.nan), ValueError),
    (True, TypeError), ((None, np.bool_(True), 0), TypeError), ("1", TypeError),
    ((None, "1", 0), TypeError), (np.ma.array((1., 2., 3.)), TypeError),
])
def test_invalid_physical_border_margin(margin, error):
    labels = np.zeros((2, 3, 5), dtype=np.uint16)
    with pytest.raises(error, match="border_margin_um"):
        refine_segmentation_to_reference(labels, labels, **PHYSICAL, pairs={}, border_margin_um=margin)


@pytest.mark.parametrize("bad, error, message", [
    (np.zeros((2, 3), int), ValueError, "axes"),
    (np.zeros((5, 3, 2), int), ValueError, "identical"),
    (np.zeros((2, 3, 5), bool), TypeError, "integer dtype"),
    (np.ones((2, 3, 5), int)*-1, ValueError, "nonnegative"),
    (np.ma.array(np.ones((2, 3, 5), int)), TypeError, "unmasked integer"),
])
def test_invalid_volume_rasters(bad, error, message):
    with pytest.raises(error, match=message):
        refine_segmentation_to_reference(np.zeros((2, 3, 5), int), bad, **PHYSICAL, overlap_threshold=.5)


@pytest.mark.parametrize("shape", [(3, 5, 7), (0, 5, 7), (3, 0, 7), (3, 5, 0)])
def test_empty_native_segmentation(shape):
    labels = np.zeros(shape, dtype=np.uint64)
    result, report = refine_segmentation_to_reference(labels, labels, **PHYSICAL, overlap_threshold=.5)
    assert result.dtype == labels.dtype and result.shape == shape and result is not labels
    assert report["instances"] == {} and report["matching_method"] == "reciprocal"
    assert report["voxel_spacing_um"] == PHYSICAL["voxel_spacing_um"]
    assert report["qc_criteria"]["border_margin_um"] is None


@pytest.mark.parametrize("mode, status", [
    ("unique", "matched_reciprocal"), ("split", "one_to_many"), ("merge", "many_to_one"),
    ("disjoint", "no_positive_intersection"), ("below", "insufficient_relative_overlap"),
])
def test_automatic_correspondence_and_positive_evidence(mode, status):
    target = np.zeros((3, 5, 12), dtype=np.uint64)
    reference = np.zeros_like(target)
    target[1, 2, 2:6] = 50
    reference[1, 2, 2:6] = 70
    if mode == "split":
        reference[1, 2, 4:6] = 71
    elif mode == "merge":
        target[1, 2, 4:6] = 51
    elif mode == "disjoint":
        reference = np.roll(reference, 4, axis=-1)
    elif mode in ("unique", "below"):
        reference = np.roll(reference, 2 if mode == "unique" else 3, axis=-1)
    _, report = refine_segmentation_to_reference(target, reference, **PHYSICAL, overlap_threshold=.5)
    record = report["instances"][50]
    assert record["matching_status"] == status
    if mode == "unique":
        assert record["overlaps"][70]["relative_overlap"] == .5
        assert record["reference_id"] == 70
    if mode == "disjoint":
        assert record["overlaps"] == {}
    if mode == "below":
        assert record["overlaps"][70]["relative_overlap"] == .25
        assert not record["overlaps"][70]["qualifies"]
    if mode in ("split", "merge"):
        assert record["reference_id"] is None
        assert record["overlaps"][70]["qualified_target_count"] == (2 if mode == "merge" else 1)


@pytest.mark.parametrize("policy", ["keep", "reject"])
@pytest.mark.parametrize("mapping", ["supplied", "empty", "disjoint"])
def test_explicit_pairs_are_complete_and_do_not_create_ownership(mapping, policy):
    target = np.zeros((3, 7, 11), dtype=np.uint64)
    reference = np.zeros_like(target)
    wide_id = 2**64 - 2
    target[1, 2:4, 2:4] = wide_id
    target[1, 2:4, 7:9] = 10
    reference[1, 2:4, 2:4] = 20
    reference[1, 2:4, 7:9] = 30
    pairs = {"supplied": {wide_id: 20}, "empty": {}, "disjoint": {wide_id: 30}}[mapping]
    result, report = refine_segmentation_to_reference(target, reference, **PHYSICAL,
                                                     pairs=pairs, on_failure=policy)
    if policy == "keep":
        np.testing.assert_array_equal(result, target)
    else:
        expected = np.where(target == wide_id, target, 0) if mapping == "supplied" else np.zeros_like(target)
        np.testing.assert_array_equal(result, expected)
    record = report["instances"][wide_id]
    assert report["instances"][10]["matching_status"] == "omitted_from_pairs"
    if mapping == "supplied":
        assert record["decision"] == "accepted_unchanged"
        assert not record["contraction_applied"]
        assert record["output_id"] == wide_id
    elif mapping == "disjoint":
        assert record["matching_status"] == "explicit_no_intersection"
        assert record["contraction"] is None
        assert record["qc"]["reference_coverage"] == 0.
        assert record["qc"]["reference_border_distances_um"] is not None
        assert 20 in record["overlaps"]


@pytest.mark.parametrize("margin, fails", [
    (None, False), ((None, None, None), False), (0., True),
    ((None, .5, 0.), False), ((None, 1., 0.), True),
    ((None, np.nextafter(1., 0.), 0.), False),
    (np.array([0., .5, .5]), True), ((None, 0., 0.), False),
])
def test_physical_border_margin_is_inclusive_and_axes_can_be_disabled(margin, fails):
    target = np.zeros((1, 9, 11), dtype=np.int16)
    target[:, 2:5, 3:6] = 7
    result, report = refine_segmentation_to_reference(
        target, target, **PHYSICAL, pairs={7: 7}, border_margin_um=margin, on_failure="reject",
    )
    record = report["instances"][7]
    qc = record["qc"]
    assert qc["target_border_distances_um"] == (0., 1., 2.25)
    assert qc["target_touches_border_axes"] == (True, False, False)
    assert qc["reference_touches_border_axes"] == (True, False, False)
    assert qc["target_touches_border"] and qc["reference_touches_border"]
    assert record["failed_criteria"] == (["border_margin_um"] if fails else [])
    if margin is None or all(v is None for v in np.atleast_1d(margin)):
        assert qc["target_within_border_margin"] is None
        assert qc["target_within_border_margin_axes"] == (None, None, None)
    if isinstance(margin, tuple):
        assert qc["target_within_border_margin_axes"][0] is None
    np.testing.assert_array_equal(result, np.zeros_like(target) if fails else target)


@pytest.mark.parametrize("which", ["target", "reference"])
def test_either_original_mask_can_fail_native_border_qc(which):
    target = np.zeros((5, 7, 11), dtype=np.uint16)
    reference = np.zeros_like(target)
    target[1:4, 2:5, 3:7] = 3
    reference[1:4, 2:5, 3:7] = 8
    if which == "target":
        target[2, 0:3, 4] = 3
    else:
        reference[2, 0:3, 4] = 8
    result, report = refine_segmentation_to_reference(
        target, reference, **PHYSICAL, pairs={3: 8},
        border_margin_um=(None, 0., None), on_failure="keep",
    )
    record = report["instances"][3]
    assert record["qc"][f"{which}_within_border_margin_axes"] == (None, True, None)
    other = "reference" if which == "target" else "target"
    assert record["qc"][f"{other}_within_border_margin_axes"] == (None, False, None)
    assert record["failed_criteria"] == ["border_margin_um"]
    assert record["contraction"] is not None and not record["contraction_applied"]
    np.testing.assert_array_equal(result, target)


@pytest.mark.parametrize("policy", ["keep", "reject"])
@pytest.mark.parametrize("full", ["target", "reference", "both", "none"])
def test_empty_surfaces_and_all_zero_curve_are_unusable(full, policy):
    target = np.zeros((5, 7, 9), dtype=np.int32)
    reference = np.zeros_like(target)
    target[1:4, 1:6, 1:8] = 10
    reference[2:3, 2:5, 2:7] = 20
    if full in ("target", "both"):
        target[:] = 10
    if full in ("reference", "both"):
        reference[:] = 20
    result, report = refine_segmentation_to_reference(
        target, reference, **{**PHYSICAL, "max_erosion_um": 0}, pairs={10: 20}, on_failure=policy,
    )
    record = report["instances"][10]
    assert record["contraction"]["target_fills_volume"] == (full in ("target", "both"))
    assert record["contraction"]["all_scores_zero"]
    assert "zero_boundary_recall" in record["reasons"]
    assert ("empty_target_boundary" in record["reasons"]) == (full in ("target", "both"))
    assert ("empty_reference_boundary" in record["reasons"]) == (full in ("reference", "both"))
    np.testing.assert_array_equal(result, target if policy == "keep" else np.zeros_like(target))


@pytest.mark.parametrize("limit", [None, 0.])
def test_purity_is_undefined_after_valid_contraction_with_no_remaining_overlap(limit):
    target = np.array([[[0, 0, 10, 10, 10, 10, 10]]])
    reference = np.array([[[20, 20, 20, 20, 0, 0, 0]]])
    result, report = refine_segmentation_to_reference(
        target, reference, **PHYSICAL, pairs={10: 20}, min_overlap_purity=limit,
    )
    record = report["instances"][10]
    assert record["qc"]["reference_coverage"] == .5
    assert record["qc"]["boundary_recall"] == 1.
    assert record["qc"]["total_reference_overlap"] == 0
    assert record["qc"]["overlap_purity"] is None
    assert record["contraction"]["selected_radius_um"] == 1.5
    assert record["failed_criteria"] == ([] if limit is None else ["min_overlap_purity"])
    expected = target.copy()
    if limit is None:
        expected[..., :4] = 0
    np.testing.assert_array_equal(result, expected)


def test_purity_counts_only_native_positive_reference_voxels():
    target = np.zeros((3, 7, 9), dtype=np.uint16)
    reference = np.zeros_like(target)
    target[1, 2:5, 2:7] = 8
    reference[1, 2:4, 2:7] = 9
    reference[1, 4, 2:5] = 17
    _, report = refine_segmentation_to_reference(
        target, reference, **{**PHYSICAL, "max_erosion_um": 0, "boundary_tolerance_um": 1.},
        pairs={8: 9}, min_overlap_purity=1.,
    )
    record = report["instances"][8]
    qc = record["qc"]
    assert qc["reference_coverage"] == 1. and qc["original_iou"] == 10/15
    assert qc["total_reference_overlap"] == 13 and qc["overlap_purity"] == 10/13
    assert record["failed_criteria"] == ["min_overlap_purity"]


@pytest.mark.parametrize("shape", [(3, 520, 530), (2, 2, 262150), (520, 530)])
def test_bounded_blocks_join_disconnected_wide_labels(shape):
    volume = np.zeros(shape, dtype=np.uint64)
    big = 2**64 - 1
    volume.flat[0] = volume.flat[-1] = big
    volume.flat[1] = 7
    view = volume[..., ::-1]
    result = _instance_bounds(view)
    for label in (big, 7):
        occupied = np.argwhere(view == label)
        expected = tuple(slice(low, high+1) for low, high in zip(occupied.min(0), occupied.max(0)))
        assert result[label] == expected


@pytest.mark.parametrize("policy", ["keep", "reject"])
@pytest.mark.parametrize("case", ["cavity", "distant_component", "thin_extension", "border", "one_plane", "two_planes"])
def test_strided_native_instance_curve_matches_direct_full_volume(case, policy):
    target = np.zeros((7, 11, 17), dtype=np.uint64)
    wide = 2**64 - 2
    target[1:6, 2:9, 2:9] = wide
    target[2:5, 4:7, 12:15] = 5
    ref = np.zeros_like(target)
    ref[1:6, 3:8, 3:8] = 18
    ref[2:5, 4:7, 12:15] = 19
    if case == "cavity":
        target[3, 5, 5] = 0
        ref[3, 5, 5] = 0
    elif case == "distant_component":
        target[-1, -1, -1] = wide
    elif case == "thin_extension":
        target[3, 5, 9:12] = wide
    elif case == "border":
        target[:3, 4:6, 4:7] = wide
        ref[:3, 4:6, 4:7] = 18
    elif case in ("one_plane", "two_planes"):
        count = int(case == "two_planes") + 1
        target, ref = target[3:3+count], ref[3:3+count]
    target, ref = target[..., ::-1], ref[..., ::-1]
    target.flags.writeable = ref.flags.writeable = False
    before, reference_before = target.copy(), ref.copy()
    scales = PHYSICAL["voxel_spacing_um"]
    result, report = refine_segmentation_to_reference(
        target, ref, **PHYSICAL, pairs={wide: 18, 5: 19}, min_boundary_recall=.5,
        min_reference_coverage=.5, min_overlap_purity=.8, on_failure=policy,
    )
    expected = target.copy()
    for label, assigned in ((wide, 18), (5, 19)):
        original, reference = target == label, ref == assigned
        record = report["instances"][label]
        proposed, radii, recall, states = full_grid(original, reference, scales, 2.25, 0.)
        best = np.argmax(recall)
        diagnostic = record["contraction"]
        np.testing.assert_array_equal(diagnostic["radii_um"], radii)
        np.testing.assert_array_equal(diagnostic["boundary_recall"], recall)
        assert diagnostic["distinct_geometries"] == states
        assert diagnostic["selected_radius_um"] == radii[best]
        assert diagnostic["contracted_size"] == proposed.sum()
        assert diagnostic["contracted_components"] == ndi.label(proposed, np.ones((3, 3, 3), bool))[1]
        intersection = np.count_nonzero(original & reference)
        coverage = intersection / np.count_nonzero(reference)
        denominator = np.count_nonzero(proposed & (ref > 0))
        purity = np.count_nonzero(proposed & reference) / denominator if denominator else None
        qc = record["qc"]
        assert qc["reference_coverage"] == coverage
        assert qc["boundary_recall"] == recall[best]
        assert qc["overlap_purity"] == purity
        assert qc["original_iou"] == intersection / np.count_nonzero(original | reference)
        passed = coverage >= .5 and recall[best] >= .5 and purity is not None and purity >= .8
        if not passed and policy == "reject":
            expected[original] = 0
        elif passed:
            expected[original & ~proposed] = 0
        assert record["final_size"] == np.count_nonzero(expected == label)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(target, before)
    np.testing.assert_array_equal(ref, reference_before)
    assert result.dtype == target.dtype and not np.shares_memory(result, target)
    assert np.all((result == 0) | (result == target))


def test_nested_contraction_report_matches_every_primitive_field():
    target = np.zeros((7, 9, 13), dtype=np.uint32)
    target[2:5, 2:7, 2:9] = 10
    ref = np.zeros_like(target)
    ref[2:5, 3:6, 3:8] = 19
    _, inner = contract_volume_to_reference(target == 10, ref == 19, **PHYSICAL)
    _, report = refine_segmentation_to_reference(target, ref, **PHYSICAL, pairs={10: 19})
    actual = report["instances"][10]["contraction"]
    assert list(actual) == list(inner)
    for key in inner:
        np.testing.assert_equal(actual[key], inner[key])
