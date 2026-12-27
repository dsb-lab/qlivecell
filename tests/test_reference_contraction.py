import numpy as np
import pytest
from scipy import ndimage as ndi
from skimage.measure import label
from skimage.segmentation import find_boundaries

from qlivecell import contract_mask_to_reference


def full_grid(target, reference, maximum, tolerance):
    """Independent sweep using the original full-image calculation."""
    depth = ndi.distance_transform_edt(target)
    reference_boundary = find_boundaries(reference, mode="inner")
    scores = []
    for radius in range(maximum + 1):
        boundary = find_boundaries(depth > radius, mode="inner")
        score = 0.
        if boundary.any() and reference_boundary.any():
            distance = ndi.distance_transform_edt(~boundary)
            score = float(np.mean(distance[reference_boundary] <= tolerance))
        scores.append(score)
    best = int(np.argmax(scores))
    return depth > best, np.array(scores), best


def test_uniform_contraction_and_exact_radius():
    target = np.zeros((15, 21), dtype=bool)
    target[3:12, 4:13] = True
    reference = np.zeros_like(target)
    reference[5:10, 6:11] = True

    mask, report = contract_mask_to_reference(
        target, reference, max_erosion_px=6, boundary_tolerance_px=0.,
    )
    np.testing.assert_array_equal(mask, reference)
    np.testing.assert_array_equal(report["radii_px"], np.arange(7))
    np.testing.assert_array_equal(report["boundary_recall"], [0., 0., 1., 0., 0., 0., 0.])
    assert report["selected_radius_px"] == 2 and report["selected_score"] == 1.
    assert report["target_size"] == 81 and report["reference_size"] == 25
    assert report["contracted_size"] == 25 and report["removed_size"] == 56
    assert report["target_components"] == report["contracted_components"] == 1
    assert not report["maximum_at_limit"] and not report["all_scores_zero"]


@pytest.mark.parametrize("tolerance, expected_radius", [(1., 0), (np.nextafter(1., 0.), 1)])
def test_inclusive_tolerance(tolerance, expected_radius):
    target = np.zeros((11, 13), dtype=bool)
    target[2:9, 3:10] = True
    reference = np.zeros_like(target)
    reference[3:8, 4:9] = True
    mask, report = contract_mask_to_reference(
        target, reference, max_erosion_px=np.int64(1), boundary_tolerance_px=tolerance,
    )
    np.testing.assert_array_equal(mask, target if expected_radius == 0 else reference)
    np.testing.assert_array_equal(report["boundary_recall"], [float(expected_radius == 0), 1.])
    assert report["selected_radius_px"] == expected_radius
    assert report["maximum_at_limit"]


def test_identical_masks_choose_smallest_radius_on_tie():
    target = np.zeros((9, 9), dtype=bool)
    target[2:7, 2:7] = True
    contracted, report = contract_mask_to_reference(
        target, target, max_erosion_px=3, boundary_tolerance_px=np.sqrt(2.),
    )
    np.testing.assert_array_equal(contracted, target)
    np.testing.assert_array_equal(report["boundary_recall"], [1., 1., 0., 0.])
    assert report["selected_radius_px"] == 0
    assert not np.shares_memory(contracted, target)


def test_target_smaller_than_reference_is_preserved():
    target = np.zeros((10, 13), dtype=bool)
    target[3:7, 4:8] = True
    reference = np.zeros_like(target)
    reference[2:8, 3:9] = True
    mask, report = contract_mask_to_reference(
        target, reference, max_erosion_px=3, boundary_tolerance_px=1.5,
    )
    np.testing.assert_array_equal(mask, target)
    assert report["selected_radius_px"] == 0


def test_nonoverlapping_masks_are_scored_without_rejection():
    target = np.zeros((10, 16), dtype=bool)
    target[1:4, 1:4] = True
    reference = np.zeros_like(target)
    reference[7:9, 12:15] = True
    mask, report = contract_mask_to_reference(
        target, reference, max_erosion_px=4, boundary_tolerance_px=1.,
    )
    np.testing.assert_array_equal(mask, target)
    np.testing.assert_array_equal(report["boundary_recall"], np.zeros(5))
    assert report["all_scores_zero"] and report["maximum_at_limit"]
    assert report["selected_radius_px"] == 0 and not report["reference_boundary_empty"]


def test_boundary_objective_does_not_penalize_remote_target_component():
    reference = np.zeros((21, 29), dtype=bool)
    reference[2:9, 3:10] = True
    target = reference.copy()
    target[16:19, 20:24] = True
    mask, report = contract_mask_to_reference(
        target, reference, max_erosion_px=3, boundary_tolerance_px=0.,
    )
    np.testing.assert_array_equal(mask, target)
    assert report["selected_score"] == 1.
    assert report["target_components"] == report["contracted_components"] == 2


@pytest.mark.parametrize("half_width", [0, 3], ids=["thin", "thick"])
def test_protrusions_are_contracted_with_the_body(half_width):
    target = np.zeros((30, 48), dtype=bool)
    target[4:25, 4:25] = True
    target[14-half_width:15+half_width, 25:44] = True
    reference = np.zeros_like(target)
    reference[6:23, 6:23] = True
    expected, curve, radius = full_grid(target, reference, 5, 0.)
    mask, report = contract_mask_to_reference(
        target, reference, max_erosion_px=5, boundary_tolerance_px=0.,
    )
    assert radius == report["selected_radius_px"] == 2
    np.testing.assert_array_equal(mask, expected)
    np.testing.assert_array_equal(report["boundary_recall"], curve)
    assert mask[:, 27:].any() == bool(half_width)


def test_contraction_can_split_an_original_component():
    target = np.zeros((15, 24), dtype=bool)
    target[3:12, 2:10] = True
    target[3:12, 14:22] = True
    target[7, 10:14] = True
    reference = np.zeros_like(target)
    reference[4:11, 3:9] = True
    reference[4:11, 15:21] = True
    mask, report = contract_mask_to_reference(
        target, reference, max_erosion_px=3, boundary_tolerance_px=0.,
    )
    assert report["selected_radius_px"] == 1
    assert report["target_components"] == 1 and report["contracted_components"] == 2
    assert not mask[:, 10:14].any()


@pytest.mark.parametrize("case", ["hole", "far_components", "border", "full_target", "full_reference",
                                  "full_both", "thin_row", "one_pixel", "diagonal"])
def test_boundary_conventions_on_native_grid(case):
    target = np.zeros((21, 37), dtype=bool)
    reference = np.zeros_like(target)
    target[5:16, 5:18] = True
    reference[6:15, 6:17] = True
    if case == "hole":
        target[8:11, 9:13] = False
        reference[7:12, 8:14] = False
    elif case == "far_components":
        target[16:21, 33:37] = True
        reference[17:21, 34:37] = True
    elif case == "border":
        target[:8, :8] = True
        reference[:7, :7] = True
    elif case in ("full_target", "full_both"):
        target[:] = True
        if case == "full_both":
            reference[:] = True
    elif case == "full_reference":
        reference[:] = True
    elif case == "thin_row":
        target = target[8:9]
        reference = reference[8:9]
    elif case == "one_pixel":
        target = reference = np.ones((1, 1), dtype=bool)
    else:
        target = reference = np.eye(5, dtype=bool)

    oracle, scores, best = full_grid(target, reference, 7, np.sqrt(2.))
    mask, report = contract_mask_to_reference(
        target, reference, max_erosion_px=7, boundary_tolerance_px=np.sqrt(2.),
    )
    np.testing.assert_array_equal(mask, oracle)
    np.testing.assert_array_equal(report["boundary_recall"], scores)
    assert report["selected_radius_px"] == best
    assert report["target_components"] == int(label(target, connectivity=2).max())
    assert report["contracted_components"] == int(label(mask, connectivity=2).max())
    assert report["target_boundary_empty"] == (not find_boundaries(target, mode="inner").any())
    assert report["reference_boundary_empty"] == (not find_boundaries(reference, mode="inner").any())
    assert report["contracted_boundary_empty"] == (not find_boundaries(mask, mode="inner").any())


@pytest.mark.parametrize("case", ["empty_target", "empty_reference", "both_empty", "zero_y", "zero_x"])
def test_empty_masks_have_zero_scores_and_keep_the_target(case):
    shape = (0, 9) if case == "zero_y" else (7, 0) if case == "zero_x" else (7, 9)
    target = np.zeros(shape, dtype=bool)
    reference = np.zeros(shape, dtype=bool)
    if case == "empty_target":
        reference[2:4, 2:4] = True
    if case == "empty_reference":
        target[2:4, 2:4] = True
    mask, report = contract_mask_to_reference(
        target, reference, max_erosion_px=4, boundary_tolerance_px=2.,
    )
    np.testing.assert_array_equal(mask, target)
    np.testing.assert_array_equal(report["boundary_recall"], np.zeros(5))
    assert report["selected_radius_px"] == 0
    assert report["all_scores_zero"] and report["maximum_at_limit"]
    assert report["target_boundary_empty"] == (case != "empty_reference")
    assert report["reference_boundary_empty"] == (case != "empty_target")
    assert report["contracted_boundary_empty"] == report["target_boundary_empty"]


def test_noncontiguous_read_only_arrays_stay_unchanged():
    target = np.zeros((15, 18), dtype=bool)
    target[3:10, 4:13] = True
    reference = np.zeros_like(target)
    reference[4:9, 5:12] = True
    views = target.T[::-1, ::2], reference.T[::-1, ::2]
    copies = [view.copy() for view in views]
    for view in views:
        view.flags.writeable = False
    expected, scores, _ = full_grid(*copies, 4, .5)
    mask, report = contract_mask_to_reference(
        *views, max_erosion_px=4, boundary_tolerance_px=.5,
    )
    np.testing.assert_array_equal(mask, expected)
    np.testing.assert_array_equal(report["boundary_recall"], scores)
    for view, copy in zip(views, copies):
        np.testing.assert_array_equal(view, copy)
        assert not np.shares_memory(view, mask)


@pytest.mark.parametrize("invalid", [None, [[False]], np.zeros((2, 2), dtype=np.uint8),
                                    np.ma.array(np.ones((2, 2), dtype=bool))])
def test_invalid_mask_types(invalid):
    with pytest.raises(TypeError, match="Boolean NumPy"):
        contract_mask_to_reference(
            np.zeros((2, 2), dtype=bool), invalid, max_erosion_px=1, boundary_tolerance_px=0,
        )


@pytest.mark.parametrize("shape", [(3,), (2, 3), (2, 2, 2)])
def test_invalid_mask_shape(shape):
    with pytest.raises(ValueError, match="two-dimensional YX shape"):
        contract_mask_to_reference(
            np.zeros((2, 2), dtype=bool), np.zeros(shape, dtype=bool),
            max_erosion_px=1, boundary_tolerance_px=0,
        )


@pytest.mark.parametrize("maximum, error", [
    (-1, ValueError), (10**30, ValueError), (1.0, TypeError), (True, TypeError),
    (np.bool_(True), TypeError), (np.inf, TypeError), ("2", TypeError),
])
def test_invalid_maximum_radius(maximum, error):
    mask = np.zeros((4, 5), dtype=bool)
    with pytest.raises(error, match="max_erosion_px"):
        contract_mask_to_reference(mask, mask, max_erosion_px=maximum, boundary_tolerance_px=1)


@pytest.mark.parametrize("tolerance, error", [
    (-.1, ValueError), (np.nan, ValueError), (np.inf, ValueError),
    (False, TypeError), (np.bool_(False), TypeError), ("1", TypeError),
])
def test_invalid_tolerance(tolerance, error):
    mask = np.zeros((4, 5), dtype=bool)
    with pytest.raises(error, match="boundary_tolerance_px"):
        contract_mask_to_reference(mask, mask, max_erosion_px=2, boundary_tolerance_px=tolerance)


@pytest.mark.parametrize("options, missing", [
    ({}, "max_erosion_px"), ({"max_erosion_px": 0}, "boundary_tolerance_px"),
])
def test_requires_explicit_contraction_parameters(options, missing):
    mask = np.zeros((4, 5), dtype=bool)
    with pytest.raises(TypeError, match=missing):
        contract_mask_to_reference(mask, mask, **options)


@pytest.mark.parametrize("tolerance", [0., .5, 1., np.sqrt(2.), 2.5])
def test_randomized_curves_and_masks_match_full_grid(tolerance):
    rng = np.random.default_rng(42)
    for case in range(32):
        target = ndi.binary_dilation(rng.random((39, 67)) < .018, iterations=case % 4 + 1)
        if case % 3 == 0:
            target[:18] = 0
        reference = np.roll(target, case % 7 - 3, axis=1)
        reference[20:23, 18:25] = True
        maximum = case % 13
        expected, scores, best = full_grid(target, reference, maximum, tolerance)
        mask, report = contract_mask_to_reference(
            target, reference, max_erosion_px=maximum, boundary_tolerance_px=tolerance,
        )
        np.testing.assert_array_equal(mask, expected)
        np.testing.assert_array_equal(report["radii_px"], np.arange(maximum + 1))
        np.testing.assert_array_equal(report["boundary_recall"], scores)
        assert report["selected_radius_px"] == best
        assert report["selected_score"] == scores[best]
        assert report["maximum_at_limit"] == (scores[-1] == scores[best])
        assert report["all_scores_zero"] == (scores[best] == 0.)
        assert not (mask & ~target).any()
