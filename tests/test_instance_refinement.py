import numpy as np
import pytest
from skimage.segmentation import find_boundaries

from qlivecell import refine_segmentation_to_reference
from test_reference_contraction import full_grid


def test_reciprocal_match_contracts_and_preserves_target_id():
    target = np.zeros((15, 21), dtype=np.uint64)
    target[3:12, 4:13] = 2**64 - 1
    reference = np.zeros_like(target)
    reference[5:10, 6:11] = 2**63 + 13

    result, report = refine_segmentation_to_reference(
        target, reference, max_erosion_px=6, boundary_tolerance_px=0, overlap_threshold=1.,
    )
    label = 2**64 - 1
    np.testing.assert_array_equal(result, np.where(reference != 0, np.uint64(label), 0))
    assert result.dtype == target.dtype
    assert report["matching_method"] == "reciprocal" and report["overlap_threshold"] == 1.
    record = report["instances"][label]
    assert record["matching_status"] == "matched_reciprocal"
    assert record["target_id"] == record["output_id"] == label
    assert record["reference_id"] == 2**63 + 13
    assert record["original_size"] == 81 and record["final_size"] == 25
    assert record["contraction"]["selected_radius_px"] == 2
    assert record["contraction"]["removed_size"] == 56
    assert record["qc"] == {
        "reference_coverage": 1., "boundary_recall": 1., "overlap_purity": 1.,
        "total_reference_overlap": 25, "original_iou": 25/81,
        "target_touches_border": False, "reference_touches_border": False,
        "target_within_border_margin": None, "reference_within_border_margin": None,
    }
    assert record["decision"] == "refined" and record["contraction_applied"]
    assert record["failed_criteria"] == [] and record["reasons"] == ["accepted_contraction"]


@pytest.mark.parametrize("threshold, status", [(.5, "matched_reciprocal"),
                                               (np.nextafter(.5, 1.), "insufficient_relative_overlap")])
def test_exact_threshold_and_below_threshold_intersections(threshold, status):
    target = np.array([[0, 0, 2, 2, 2, 2, 0, 0]])
    reference = np.array([[5, 5, 5, 5, 0, 6, 6, 6]])
    _, report = refine_segmentation_to_reference(
        target, reference, max_erosion_px=0, boundary_tolerance_px=1, overlap_threshold=threshold,
    )
    record = report["instances"][2]
    assert record["matching_status"] == status
    overlaps = record["overlaps"]
    assert overlaps[5]["intersection"] == 2 and overlaps[5]["relative_overlap"] == .5
    assert overlaps[5]["qualifies"] == (threshold == .5)
    assert overlaps[6]["intersection"] == 1 and not overlaps[6]["qualifies"]


@pytest.mark.parametrize("reverse, status", [(False, "one_to_many"), (True, "many_to_one")])
@pytest.mark.parametrize("policy", ["keep", "reject"])
def test_split_and_merge_are_reported_without_selecting_a_partner(reverse, status, policy):
    single = np.array([[9, 9, 9, 9, 0]])
    split = np.array([[7, 7, 8, 8, 0]])
    target, reference = (split, single) if reverse else (single, split)
    result, report = refine_segmentation_to_reference(
        target, reference, max_erosion_px=1, boundary_tolerance_px=0,
        overlap_threshold=1., on_failure=policy,
    )
    np.testing.assert_array_equal(result, target if policy == "keep" else np.zeros_like(target))
    for record in report["instances"].values():
        assert record["matching_status"] == status and record["reference_id"] is None
        assert record["reasons"] == [status]
        assert record["contraction"] is None and not record["contraction_applied"]
        assert record["decision"] == ("kept_on_failure" if policy == "keep" else "rejected_target")
        assert all(pair["qualifies"] for pair in record["overlaps"].values())


@pytest.mark.parametrize("policy", ["keep", "reject"])
def test_explicit_mapping_omits_otherwise_eligible_target(policy):
    target = np.zeros((17, 26), dtype=np.uint16)
    target[2:9, 2:9] = 10
    target[2:9, 14:21] = 20
    reference = np.zeros_like(target)
    reference[3:8, 3:8] = 7
    reference[3:8, 15:20] = 8
    reference[5, 2] = 9
    result, report = refine_segmentation_to_reference(
        target, reference, max_erosion_px=3, boundary_tolerance_px=0, pairs={10: 7}, on_failure=policy,
    )
    expected = np.where(reference == 7, 10, 0)
    if policy == "keep":
        expected[target == 20] = 20
    np.testing.assert_array_equal(result, expected)
    assert report["matching_method"] == "explicit" and report["overlap_threshold"] is None
    a, b = [report["instances"][i] for i in (10, 20)]
    assert a["matching_status"] == "matched_explicit" and a["reference_id"] == 7
    assert set(a["overlaps"]) == {7, 9}
    assert all(pair["qualifies"] is None for pair in a["overlaps"].values())
    assert b["matching_status"] == "omitted_from_pairs"
    assert b["reference_id"] is None and b["contraction"] is None


@pytest.mark.parametrize("policy", ["keep", "reject"])
@pytest.mark.parametrize("explicit", [False, True])
def test_disjoint_pairs_never_contract_even_at_zero_threshold(explicit, policy):
    target = np.zeros((12, 14), dtype=np.uint8)
    target[2:6, 2:6] = 13
    reference = np.zeros_like(target)
    reference[7:10, 7:10] = 9
    match = {"pairs": {13: 9}} if explicit else {"overlap_threshold": 0}
    result, report = refine_segmentation_to_reference(
        target, reference, max_erosion_px=5, boundary_tolerance_px=8, on_failure=policy, **match,
    )
    np.testing.assert_array_equal(result, target if policy == "keep" else np.zeros_like(target))
    record = report["instances"][13]
    assert record["matching_status"] == ("explicit_no_intersection" if explicit else "no_positive_intersection")
    assert record["contraction"] is None and record["overlaps"] == {}
    assert record["qc"]["reference_coverage"] == (0. if explicit else None)
    assert record["qc"]["original_iou"] == (0. if explicit else None)
    assert record["qc"]["overlap_purity"] is None


@pytest.mark.parametrize("policy", ["keep", "reject"])
def test_optional_qc_thresholds_and_simultaneous_failures(policy):
    target = np.zeros((18, 22), dtype=np.uint8)
    target[1:12, 1:13] = 9
    reference = np.zeros_like(target)
    reference[3:10, 3:14] = 1
    reference[5:7, 4:7] = 2
    options = dict(max_erosion_px=4, boundary_tolerance_px=0, pairs={9: 1})
    edited, permissive = refine_segmentation_to_reference(target, reference, **options)
    qc = permissive["instances"][9]["qc"]
    assert 0 < qc["reference_coverage"] < 1 and 0 < qc["boundary_recall"] < 1
    assert 0 < qc["overlap_purity"] < 1 and permissive["instances"][9]["contraction_applied"]
    assert edited.any()
    np.testing.assert_array_equal(np.unique(edited), [0, 9])

    result, report = refine_segmentation_to_reference(
        target, reference, **options, min_reference_coverage=1., min_boundary_recall=1.,
        min_overlap_purity=1., border_margin_px=1, on_failure=policy,
    )
    record = report["instances"][9]
    assert record["failed_criteria"] == [
        "min_reference_coverage", "min_boundary_recall", "min_overlap_purity", "border_margin_px",
    ]
    assert record["qc"]["target_within_border_margin"]
    assert not record["qc"]["target_touches_border"]
    assert not record["contraction_applied"]
    np.testing.assert_array_equal(result, target if policy == "keep" else np.zeros_like(target))
    assert record["final_size"] == (132 if policy == "keep" else 0)


def test_purity_excludes_background_and_iou_remains_diagnostic():
    target = np.zeros((13, 17), dtype=np.int16)
    target[2:11, 3:14] = 10
    reference = np.zeros_like(target)
    reference[4:9, 5:12] = 20
    reference[5:7, 6:9] = 0
    result, report = refine_segmentation_to_reference(
        target, reference, max_erosion_px=5, boundary_tolerance_px=0, pairs={10: 20},
        min_reference_coverage=1, min_overlap_purity=1, on_failure="reject",
    )
    record = report["instances"][10]
    assert record["qc"]["original_iou"] == 29/99
    assert record["failed_criteria"] == [] and record["qc"]["overlap_purity"] == 1.
    assert record["qc"]["total_reference_overlap"] == 29
    assert record["final_size"] > 29 and np.any((result != 0) & (reference == 0))


@pytest.mark.parametrize("limit", [None, 0.])
def test_zero_purity_denominator_is_undefined(limit):
    target = np.ones((5, 5), dtype=np.uint8)
    reference = np.zeros_like(target)
    reference[0, 0] = 3
    result, report = refine_segmentation_to_reference(
        target, reference, max_erosion_px=4, boundary_tolerance_px=1,
        pairs={1: 3}, min_overlap_purity=limit,
    )
    record = report["instances"][1]
    assert record["contraction"]["selected_radius_px"] == 1
    assert record["qc"]["total_reference_overlap"] == 0
    assert record["qc"]["overlap_purity"] is None
    assert record["failed_criteria"] == ([] if limit is None else ["min_overlap_purity"])
    assert "empty_target_boundary" in record["reasons"]
    np.testing.assert_array_equal(result, target)


@pytest.mark.parametrize("margin, kept", [(None, True), (0, False)])
def test_shape_on_true_image_border(margin, kept):
    target = np.zeros((15, 21), dtype=np.int16)
    target[:9, :9] = 12
    reference = np.zeros_like(target)
    reference[:7, :7] = 6
    result, report = refine_segmentation_to_reference(
        target, reference, max_erosion_px=4, boundary_tolerance_px=0,
        pairs={12: 6}, border_margin_px=margin, on_failure="reject",
    )
    record = report["instances"][12]
    assert record["qc"]["target_touches_border"] and record["qc"]["reference_touches_border"]
    assert record["failed_criteria"] == ([] if kept else ["border_margin_px"])
    expected, curve, best = full_grid(target == 12, reference == 6, 4, 0)
    assert best > 0
    np.testing.assert_array_equal(record["contraction"]["boundary_recall"], curve)
    np.testing.assert_array_equal(result, expected.astype(target.dtype)*12 if kept else np.zeros_like(target))


@pytest.mark.parametrize("blank", ["target", "reference", "both", "zero_y", "zero_x"])
def test_empty_rasters(blank):
    shape = (0, 5) if blank == "zero_y" else (5, 0) if blank == "zero_x" else (5, 5)
    target = np.zeros(shape, dtype=np.int32)
    reference = np.zeros_like(target)
    if blank == "target":
        reference[1:3, 1:3] = 1
    if blank == "reference":
        target[1:3, 1:3] = 10
    result, report = refine_segmentation_to_reference(
        target, reference, max_erosion_px=3, boundary_tolerance_px=0, overlap_threshold=0,
    )
    np.testing.assert_array_equal(result, target)
    if blank == "reference":
        assert report["instances"][10]["matching_status"] == "no_positive_intersection"
    else:
        assert report["instances"] == {}


@pytest.mark.parametrize("full_reference", [False, True])
def test_degenerate_curves_are_reported(full_reference):
    target = np.zeros((13, 16), dtype=int)
    reference = np.zeros_like(target)
    target[1:5, 2:6] = 2
    reference[3:9, 4:12] = 7
    if full_reference:
        reference[:] = 7
    result, report = refine_segmentation_to_reference(
        target, reference, max_erosion_px=3, boundary_tolerance_px=0,
        pairs={2: 7}, on_failure="keep",
    )
    record = report["instances"][2]
    # The crossing rectangles share a pair of boundary pixels at radius zero.
    if full_reference:
        assert record["contraction"]["all_scores_zero"]
        assert record["contraction"]["reference_boundary_empty"]
        assert record["reasons"] == ["empty_reference_boundary", "zero_boundary_recall"]
        assert record["decision"] == "kept_on_failure"
    else:
        assert record["decision"] == "accepted_unchanged"
    np.testing.assert_array_equal(result, target)


def test_all_zero_curve_with_nonempty_boundaries_and_positive_intersection():
    target = np.zeros((12, 12), dtype=np.uint16)
    target[4:7, 4:7] = 12
    reference = np.zeros_like(target)
    reference[1:10, 1:10] = 14
    result, report = refine_segmentation_to_reference(
        target, reference, max_erosion_px=4, boundary_tolerance_px=0,
        pairs={12: 14}, on_failure="reject",
    )
    record = report["instances"][12]
    assert not record["contraction"]["reference_boundary_empty"]
    assert record["contraction"]["all_scores_zero"] and record["contraction"]["maximum_at_limit"]
    assert record["reasons"] == ["zero_boundary_recall"] and record["decision"] == "rejected_target"
    assert not result.any()


def test_components_can_split_and_radius_limit_does_not_reject():
    target = np.zeros((15, 24), dtype=np.uint16)
    target[3:12, 2:10] = 10
    target[3:12, 14:22] = 10
    target[7, 10:14] = 10
    reference = np.zeros_like(target)
    reference[4:11, 3:9] = 12
    reference[4:11, 15:21] = 12
    result, report = refine_segmentation_to_reference(
        target, reference, max_erosion_px=1, boundary_tolerance_px=0,
        pairs={10: 12}, on_failure="reject",
    )
    record = report["instances"][10]
    assert record["decision"] == "refined" and record["contraction"]["maximum_at_limit"]
    assert record["contraction"]["target_components"] == 1
    assert record["contraction"]["contracted_components"] == 2
    expected, curve, best = full_grid(target == 10, reference == 12, 1, 0)
    assert best == 1
    np.testing.assert_array_equal(record["contraction"]["boundary_recall"], curve)
    np.testing.assert_array_equal(result, expected.astype(np.uint16)*10)


@pytest.mark.parametrize("width", [0, 2])
def test_read_only_noncontiguous_geometry_with_holes_and_protrusions(width):
    t = np.zeros((80, 90), dtype=">u8")
    r = np.zeros_like(t)
    label = 2**64-2
    t[6:32, 7:31] = label
    t[15:20, 15:22] = 0
    t[20-width:21+width, 31:66] = label
    t[68:78, 70:79] = label
    r[7:31, 8:30] = 9
    r[14:21, 14:23] = 0
    r[69:77, 71:78] = 9
    target, reference = t[::-2, ::-1], r[::-2, ::-1]
    target.flags.writeable = reference.flags.writeable = False
    target_before, reference_before = target.copy(), reference.copy()
    expected, curve, best = full_grid(target == label, reference == 9, 5, 1.0)
    result, report = refine_segmentation_to_reference(
        target, reference, max_erosion_px=5, boundary_tolerance_px=1., pairs={label: 9},
    )
    record = report["instances"][label]
    assert record["contraction"]["selected_radius_px"] == best
    np.testing.assert_array_equal(record["contraction"]["boundary_recall"], curve)
    np.testing.assert_array_equal(result == label, expected)
    assert result.dtype == target.dtype and not np.shares_memory(result, target)
    np.testing.assert_array_equal(target, target_before)
    np.testing.assert_array_equal(reference, reference_before)


@pytest.mark.parametrize("bad, error, message", [
    ([[1]], TypeError, "NumPy"), (np.ma.array([[1]]), TypeError, "NumPy"),
    (np.ones((2, 3), dtype=bool), TypeError, "integer dtype"),
    (np.ones((2, 3), dtype=float), TypeError, "integer dtype"),
    (np.ones((2, 3), dtype=int)*-1, ValueError, "nonnegative"),
    (np.ones((3, 2), dtype=int), ValueError, "identical"),
    (np.ones((1, 2, 3), dtype=int), ValueError, "two-dimensional"),
])
def test_invalid_rasters(bad, error, message):
    with pytest.raises(error, match=message):
        refine_segmentation_to_reference(
            np.ones((2, 3), dtype=int), bad, max_erosion_px=0,
            boundary_tolerance_px=0, overlap_threshold=.5,
        )


@pytest.mark.parametrize("options, error, message", [
    ({}, ValueError, "overlap_threshold"),
    ({"pairs": {1: 1}, "overlap_threshold": .5}, ValueError, "either"),
    ({"pairs": [(1, 1)]}, TypeError, "mapping"),
    ({"pairs": {0: 1}}, ValueError, "target ID"),
    ({"pairs": {1: 0}}, ValueError, "reference ID"),
    ({"pairs": {5: 1}}, ValueError, "target ID"),
    ({"pairs": {1: 7}}, ValueError, "reference ID"),
    ({"pairs": {1: -1}}, ValueError, "reference ID"),
    ({"pairs": {1: 1, 2: 1}}, ValueError, "one-to-one"),
    ({"pairs": {True: 1}}, TypeError, "target IDs"),
    ({"pairs": {1: 1.}}, TypeError, "reference IDs"),
    ({"overlap_threshold": np.nan}, ValueError, "overlap_threshold"),
    ({"overlap_threshold": True}, TypeError, "overlap_threshold"),
    ({"overlap_threshold": -1}, ValueError, "overlap_threshold"),
    ({"overlap_threshold": .5, "min_reference_coverage": 1.01}, ValueError, "min_reference_coverage"),
    ({"overlap_threshold": .5, "min_boundary_recall": np.inf}, ValueError, "min_boundary_recall"),
    ({"overlap_threshold": .5, "min_overlap_purity": False}, TypeError, "min_overlap_purity"),
    ({"overlap_threshold": .5, "border_margin_px": -1}, ValueError, "border_margin_px"),
    ({"overlap_threshold": .5, "border_margin_px": 1.}, TypeError, "border_margin_px"),
    ({"overlap_threshold": .5, "on_failure": "drop"}, ValueError, "on_failure"),
    ({"overlap_threshold": .5, "on_failure": []}, TypeError, "on_failure"),
])
def test_invalid_configuration(options, error, message):
    labels = np.array([[1, 2, 0]])
    with pytest.raises(error, match=message):
        refine_segmentation_to_reference(labels, labels, max_erosion_px=2, boundary_tolerance_px=1, **options)


@pytest.mark.parametrize("maximum, tolerance, message", [(-1, 1, "max_erosion_px"),
                                                          (1, np.nan, "boundary_tolerance_px")])
def test_contraction_arguments_are_validated_without_any_matches(maximum, tolerance, message):
    labels = np.zeros((2, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match=message):
        refine_segmentation_to_reference(
            labels, labels, max_erosion_px=maximum, boundary_tolerance_px=tolerance, pairs={},
        )


@pytest.mark.parametrize("threshold", [0., .45, .8, 1.])
@pytest.mark.parametrize("policy", ["keep", "reject"])
def test_randomized_matching_contracting_and_qc_match_full_grid(threshold, policy):
    rng = np.random.default_rng(42)
    for i in range(12):
        t = rng.integers(0, 5, (11, 16), dtype=np.uint16)
        r = np.roll(t, i % 3, axis=1)
        r[rng.random(r.shape) < .24] = 0
        r = r*7
        output, report = refine_segmentation_to_reference(
            t, r, max_erosion_px=4, boundary_tolerance_px=0,
            overlap_threshold=threshold, min_reference_coverage=.5,
            min_boundary_recall=.6, min_overlap_purity=.75, on_failure=policy,
        )
        expected = t.copy()
        tm = {int(label): t == label for label in np.unique(t) if label}
        rm = {int(label): r == label for label in np.unique(r) if label}
        eligible = {a: [] for a in tm}
        for a, first in tm.items():
            for b, second in rm.items():
                intersection = np.count_nonzero(first & second)
                if intersection and intersection / min(first.sum(), second.sum()) >= threshold:
                    eligible[a].append(b)
        for id, first in tm.items():
            record = report["instances"][id]
            hits = eligible[id]
            matched = (len(hits) == 1 and sum(hits[0] in partners for partners in eligible.values()) == 1)
            if not matched:
                assert record["reference_id"] is None and record["contraction"] is None
                if policy == "reject":
                    expected[first] = 0
                continue
            assert record["reference_id"] == hits[0]
            second = rm[hits[0]]
            contracted, curve, radius = full_grid(first, second, 4, 0)
            np.testing.assert_array_equal(record["contraction"]["boundary_recall"], curve)
            assert record["contraction"]["selected_radius_px"] == radius
            coverage = np.count_nonzero(first & second) / second.sum()
            denominator = np.count_nonzero(contracted & (r != 0))
            purity = np.count_nonzero(contracted & second) / denominator if denominator else None
            assert record["qc"]["reference_coverage"] == coverage
            assert record["qc"]["overlap_purity"] == purity
            assert record["qc"]["original_iou"] == np.count_nonzero(first & second) / np.count_nonzero(first | second)
            passed = (coverage >= .5 and curve[radius] >= .6 and purity is not None and purity >= .75
                      and find_boundaries(first, mode="inner").any())
            if passed:
                expected[first & ~contracted] = 0
            elif policy == "reject":
                expected[first] = 0
        np.testing.assert_array_equal(output, expected)
