import numpy as np
import pytest
from scipy import ndimage as ndi

from qlivecell import contract_volume_to_reference
from qlivecell.celltrack.core.segmentation import refinement


def full_grid(target, reference, spacing, maximum, tolerance):
    """Use full-grid depths and direct pairwise face-center distances."""
    def faces(mask):
        points, normal = [], []
        for axis in range(3):
            locations = 2 * np.argwhere(np.diff(mask, axis=axis))
            locations[:, axis] += 1
            points.extend(locations)
            normal.extend([axis] * len(locations))
        return np.asarray(points, dtype=int).reshape(-1, 3), np.asarray(normal, dtype=int)

    radii = [0.]
    depth = None
    if target.any() and not target.all():
        depth = ndi.distance_transform_edt(target, sampling=spacing)
        radii.extend(sorted({r for r in depth[target] if r <= maximum}))
    states = len(radii)
    if radii[-1] != maximum:
        radii.append(maximum)
    ref_points, axes = faces(reference)
    weights = np.array([spacing[1] * spacing[2], spacing[0] * spacing[2], spacing[0] * spacing[1]])
    ref_area = np.bincount(axes, minlength=3) @ weights
    scores = []
    winning_mask = target.copy()
    winning_score = -1.
    for radius in radii:
        mask = target if not radius or depth is None else target & (depth > radius)
        points, _ = faces(mask)
        score = 0.
        if len(points) and ref_area:
            recalled = np.zeros(3, dtype=int)
            for start in range(0, len(ref_points), 64):
                ref = ref_points[start:start+64]
                delta = (ref[:, None] - points[None, :]) * (np.asarray(spacing) / 2)
                within = (np.sqrt((delta**2).sum(axis=2)) <= tolerance).any(axis=1)
                recalled += np.bincount(axes[start:start+64][within], minlength=3)
            score = recalled @ weights / ref_area
        if score > winning_score:
            winning_mask, winning_score = mask.copy(), score
        scores.append(score)
    return winning_mask, np.array(radii), np.array(scores), states


@pytest.mark.parametrize("target, reference", [
    (None, np.zeros((2, 3, 5), bool)),
    (np.zeros((2, 3, 5), bool), np.ones((2, 3, 5), np.uint8)),
    (np.ma.array(np.zeros((2, 3, 5), bool)), np.zeros((2, 3, 5), bool)),
    (np.zeros((2, 3, 5), bool), [[[True]]]),
])
def test_invalid_masks(target, reference):
    with pytest.raises(TypeError, match="unmasked Boolean NumPy"):
        contract_volume_to_reference(target, reference, voxel_spacing_um=(1, 1, 1),
                                     max_erosion_um=1, boundary_tolerance_um=0)


@pytest.mark.parametrize("shapes", [((2, 3), (2, 3)), ((2, 3, 5), (2, 5, 3)), ((2, 3, 5, 1), (2, 3, 5, 1))])
def test_invalid_shapes(shapes):
    with pytest.raises(ValueError, match="ZYX shape"):
        contract_volume_to_reference(*[np.zeros(shape, bool) for shape in shapes],
                                     voxel_spacing_um=(1, 1, 1), max_erosion_um=1, boundary_tolerance_um=0)


@pytest.mark.parametrize("spacing, error", [
    (None, TypeError), ("123", TypeError), ((1, 1), ValueError), (np.array(1.), ValueError),
    ([[1, 1, 2]], ValueError), ((1, 0, 1), ValueError), ((-1, 1, 1), ValueError),
    ((1, np.nan, 1), ValueError), ((1, np.inf, 1), ValueError), ((1, True, 1), TypeError),
    ((1, np.bool_(False), 1), TypeError), ((1, "1", 1), TypeError), ((1, 1j, 1), TypeError),
    (np.ma.array([1., 1., 1.]), TypeError), ((1e-200, 1, 1), ValueError),
    ((1e155, 1, 1), ValueError), ((5e151, 5e151, 5e151), ValueError),
])
def test_invalid_physical_spacing(spacing, error):
    target = np.zeros((40, 40, 40), bool)
    with pytest.raises(error, match="voxel_spacing_um"):
        contract_volume_to_reference(target, target, voxel_spacing_um=spacing,
                                     max_erosion_um=0, boundary_tolerance_um=0)


@pytest.mark.parametrize("keyword", ["max_erosion_um", "boundary_tolerance_um"])
@pytest.mark.parametrize("value, error", [
    (True, TypeError), (np.bool_(False), TypeError), (None, TypeError),
    ("1", TypeError), (1 + 1j, TypeError), (np.inf, ValueError),
    (-1, ValueError), (np.nan, ValueError), (10**400, ValueError),
])
def test_invalid_limits(keyword, value, error):
    options = dict(voxel_spacing_um=(1, 1, 1), max_erosion_um=1, boundary_tolerance_um=0)
    options[keyword] = value
    with pytest.raises(error, match=keyword):
        contract_volume_to_reference(np.zeros((3, 5, 7), bool), np.zeros((3, 5, 7), bool), **options)


@pytest.mark.parametrize("maximum, expected_radii, expected_scores", [
    (0., [0.], [0.]),
    (1., [0., 1.], [0., 1.]),
    (1.4, [0., 1., 1.4], [0., 1., 1.]),
    (4., [0., 1., 2., 3., 4.], [0., 1., 0., 0., 0.]),
])
def test_exhaustive_curve_after_perfect_recall(maximum, expected_radii, expected_scores):
    target = np.zeros((7, 9, 11), bool)
    target[1:6, 2:7, 3:8] = True
    reference = np.zeros_like(target)
    reference[2:5, 3:6, 4:7] = True
    mask, report = contract_volume_to_reference(target, reference, voxel_spacing_um=np.ones(3),
                                                max_erosion_um=maximum, boundary_tolerance_um=0)
    np.testing.assert_array_equal(report["radii_um"], expected_radii)
    np.testing.assert_array_equal(report["boundary_recall"], expected_scores)
    np.testing.assert_array_equal(mask, reference if maximum else target)
    assert report["selected_radius_um"] == float(maximum != 0)
    assert report["selected_score"] == float(maximum != 0)
    assert report["distinct_geometries"] == len(expected_radii) - int(maximum in (1.4, 4.))
    assert report["global_optimum_guaranteed"] and report["score_curve_complete"]
    assert report["maximum_at_limit"] == (maximum != 4.)
    assert report["all_scores_zero"] == (maximum == 0.)
    assert report["voxel_spacing_um"] == (1., 1., 1.)
    assert report["max_erosion_um"] == maximum and report["boundary_tolerance_um"] == 0.
    assert report["target_components"] == report["contracted_components"] == 1
    assert report["target_size"] == 125 and report["reference_size"] == 27
    assert report["contracted_size"] == mask.sum()
    assert report["removed_size"] == 125 - mask.sum()
    assert not report["target_boundary_empty"] and not report["reference_boundary_empty"]
    assert not report["contracted_boundary_empty"] and not report["target_fills_volume"]


def test_separated_equal_maxima_choose_first():
    target = np.zeros((13, 13, 25), bool)
    target[4:9, 4:9, 2:7] = True
    target[2:11, 2:11, 13:22] = True
    reference = np.zeros_like(target)
    reference[5:8, 5:8, 3:6] = True
    reference[5:8, 5:8, 16:19] = True
    mask, report = contract_volume_to_reference(target, reference, voxel_spacing_um=(1, 1, 1),
                                                max_erosion_um=4., boundary_tolerance_um=0)
    np.testing.assert_array_equal(report["boundary_recall"], [0., .5, 0., .5, 0.])
    assert report["selected_radius_um"] == 1
    assert mask.sum() == 27 + 343


def test_one_ulp_erosion_transitions():
    target = np.zeros((11, 11, 11), bool)
    target[1, 1:4, 1:4] = True
    target[:, 5, 5:8] = True
    reference = np.zeros_like(target)
    reference[:, 5, 5:8] = True
    neighbor = np.nextafter(.6, np.inf)
    mask, report = contract_volume_to_reference(target, reference, voxel_spacing_um=(.6, neighbor, 2),
                                                max_erosion_um=neighbor, boundary_tolerance_um=0)
    np.testing.assert_array_equal(report["radii_um"], [0., .6, neighbor])
    np.testing.assert_array_equal(report["boundary_recall"], [1., 1., 0.])
    np.testing.assert_array_equal(mask, target)
    assert report["selected_radius_um"] == 0.
    assert report["distinct_geometries"] == 3


def test_physical_face_areas_and_any_candidate_orientation():
    target = np.zeros((3, 3, 3), bool)
    target[1, 1, 1] = True
    reference = np.zeros_like(target)
    reference[1, 1, 2] = True
    _, report = contract_volume_to_reference(target, reference, voxel_spacing_um=(3, 2, 1),
                                             max_erosion_um=0, boundary_tolerance_um=0)
    # Only the shared X-normal face coincides. The reference touches the
    # native X border, so only one X face contributes to its area.
    assert report["selected_score"] == 6 / (2*2 + 2*3 + 6)


@pytest.mark.parametrize("tolerance, score", [(0., .5), (np.nextafter(1., 0.), .5),
                                               (1., 1.), (np.nextafter(1., np.inf), 1.),
                                               (np.finfo(float).max, 1.)])
def test_inclusive_face_center_distance(tolerance, score):
    target = np.zeros((1, 1, 5), bool)
    target[0, 0, 1] = True
    reference = np.zeros_like(target)
    reference[0, 0, 2] = True
    _, report = contract_volume_to_reference(target, reference, voxel_spacing_um=(2, 3, 1),
                                             max_erosion_um=0, boundary_tolerance_um=tolerance)
    assert report["selected_score"] == score


def test_cutoff_accepts_nearer_face_of_another_orientation():
    reference_faces = np.array([[7, 6, 6]])
    candidate_faces = np.array([[3, 6, 6], [6, 5, 6], [6, 6, 7]])
    half_spacing = np.array([.75, .1, .14])
    distance = np.sqrt(.75**2 + .1**2)
    for tolerance, expected in ((np.nextafter(distance, 0.), False), (distance, True)):
        hits = refinement._nearest_volume_faces(
            reference_faces, reference_faces * half_spacing, candidate_faces, half_spacing,
            tolerance, tolerance + 1e-13,
        )
        np.testing.assert_array_equal(hits, [expected])


@pytest.mark.parametrize("case", ["empty_target", "empty_reference", "both_empty", "zero_z",
                                  "zero_y", "zero_x", "full_target", "full_reference", "full_both",
                                  "singleton_full", "distant"])
def test_empty_surfaces_and_native_background(case):
    shapes = {"zero_z": (0, 7, 11), "zero_y": (4, 0, 11), "zero_x": (4, 7, 0), "singleton_full": (1, 1, 1)}
    target = np.zeros(shapes.get(case, (4, 7, 11)), bool)
    reference = np.zeros_like(target)
    if case in ("empty_reference", "full_reference", "distant"):
        target[:3, :3, :3] = True
    if case in ("empty_target", "full_target", "distant"):
        reference[-1, -1, -1] = True
    if case in ("full_reference", "full_both", "singleton_full"):
        reference[:] = True
    if case in ("full_target", "full_both", "singleton_full"):
        target[:] = True
    mask, report = contract_volume_to_reference(target, reference, voxel_spacing_um=(1.5, .5, .5),
                                                max_erosion_um=2.1, boundary_tolerance_um=0.)
    oracle, radii, scores, states = full_grid(target, reference, (1.5, .5, .5), 2.1, 0.)
    np.testing.assert_array_equal(mask, oracle)
    np.testing.assert_array_equal(mask, target)
    np.testing.assert_array_equal(report["radii_um"], radii)
    np.testing.assert_array_equal(report["boundary_recall"], scores)
    assert report["distinct_geometries"] == states
    assert report["selected_radius_um"] == 0.
    assert report["all_scores_zero"] and report["maximum_at_limit"]
    assert report["target_fills_volume"] == bool(target.size and target.all())
    assert report["target_boundary_empty"] == (not target.any() or target.all())
    assert report["reference_boundary_empty"] == (not reference.any() or reference.all())
    assert report["contracted_boundary_empty"] == report["target_boundary_empty"]
    assert not np.shares_memory(mask, target)


@pytest.mark.parametrize("spacing", [(1., 1., 1.), (1.5, .6, .9)])
@pytest.mark.parametrize("case", ["sphere", "ellipsoid", "hole", "concave", "protrusion",
                                  "disconnected", "border", "one_plane", "two_planes"])
def test_complete_native_crop_matches_direct_full_grid(spacing, case):
    z, y, x = np.indices((9, 13, 17)) - np.array([4, 6, 7])[:, None, None, None]
    divisor = (3.4, 3.4, 3.4) if case == "sphere" else (2.5, 3.2, 4.5)
    reference = (z/divisor[0])**2 + (y/divisor[1])**2 + (x/divisor[2])**2 <= 1
    target = ndi.distance_transform_edt(~reference, sampling=spacing) <= 1.1
    if case == "hole":
        reference[4, 6, 7] = False
        target[4, 6, 7] = False
    elif case == "concave":
        reference[:, 6:8, 8:] = False
    elif case == "protrusion":
        target[4, 6, 10:16] = True
        reference[4, 6, 10:13] = True
    elif case == "disconnected":
        target[-2:, -2:, -2:] = True
        reference[0, 0, 0] = True
    elif case in ("border", "one_plane", "two_planes"):
        crop = {"border": np.s_[4:, :, :], "one_plane": np.s_[4:5, :, :], "two_planes": np.s_[4:6, :, :]}
        target, reference = target[crop[case]], reference[crop[case]]
    expected, radii, scores, states = full_grid(target, reference, spacing, 2.1, .65)
    mask, report = contract_volume_to_reference(target, reference, voxel_spacing_um=spacing,
                                                max_erosion_um=2.1, boundary_tolerance_um=.65)
    np.testing.assert_array_equal(mask, expected)
    np.testing.assert_array_equal(report["radii_um"], radii)
    np.testing.assert_array_equal(report["boundary_recall"], scores)
    assert report["selected_radius_um"] == radii[np.argmax(scores)]
    assert report["distinct_geometries"] == states
    assert mask.dtype == bool and mask.shape == target.shape and not (mask & ~target).any()


def test_read_only_strided_axes_and_physical_scaling():
    rng = np.random.default_rng(92)
    target = rng.random((5, 8, 13)) > .42
    reference = np.roll(target, 1, axis=1)
    target = target[:, ::-1, ::2]
    reference = reference[:, ::-1, ::2]
    target.flags.writeable = reference.flags.writeable = False
    target_copy, ref_copy = target.copy(), reference.copy()
    spacing = np.array((1.5, .5, .75))
    opts = dict(max_erosion_um=2.5, boundary_tolerance_um=.75)
    mask, report = contract_volume_to_reference(target, reference, voxel_spacing_um=spacing, **opts)
    scaled, scaled_report = contract_volume_to_reference(
        target, reference, voxel_spacing_um=spacing*4, max_erosion_um=10, boundary_tolerance_um=3.)
    perm = (2, 0, 1)
    permuted, permuted_report = contract_volume_to_reference(
        target.transpose(perm), reference.transpose(perm), voxel_spacing_um=spacing[list(perm)], **opts)
    np.testing.assert_array_equal(mask, scaled)
    np.testing.assert_array_equal(mask, permuted.transpose(np.argsort(perm)))
    np.testing.assert_array_equal(report["radii_um"] * 4, scaled_report["radii_um"])
    np.testing.assert_array_equal(report["boundary_recall"], scaled_report["boundary_recall"])
    np.testing.assert_array_equal(report["boundary_recall"], permuted_report["boundary_recall"])
    np.testing.assert_array_equal(target, target_copy)
    np.testing.assert_array_equal(reference, ref_copy)
    assert not np.shares_memory(mask, target)


def test_diagnostics_use_26_connected_foreground():
    target = np.zeros((5, 5, 5), bool)
    for index in (1, 2, 3):
        target[index, index, index] = True
    mask, report = contract_volume_to_reference(target, target, voxel_spacing_um=(1, 1, 1),
                                                max_erosion_um=1, boundary_tolerance_um=0)
    np.testing.assert_array_equal(mask, target)
    assert report["target_components"] == report["contracted_components"] == 1
    assert report["selected_score"] == 1.
    assert report["boundary_recall"][-1] == 0.


def test_adaptive_counterexample_exact_winner():
    target = np.zeros((39, 43, 62), bool)
    target[3:36, 5:38, 4:37] = True
    target[17:24, 18:25, 50:57] = True
    reference = np.zeros_like(target)
    reference[13:26, 15:28, 14:27] = True
    reference[17:24, 18:25, 50:57] = True
    contracted, report = contract_volume_to_reference(target, reference, voxel_spacing_um=(.25, .25, .25),
                                                       max_erosion_um=3, boundary_tolerance_um=0)
    expected = reference.copy()
    expected[:, :, 50:] = False
    np.testing.assert_array_equal(contracted, expected)
    assert report["selected_radius_um"] == 2.5
    assert report["selected_score"] == 13**2 / (13**2 + 7**2)
    assert report["target_components"] == 2 and report["contracted_components"] == 1
    assert report["distinct_geometries"] == 13


def test_off_transition_cap_and_extinction_do_not_repeat_face_search(monkeypatch):
    target = np.zeros((7, 7, 7), bool)
    target[1:6, 1:6, 1:6] = True
    reports = []
    calls = []
    nearest = refinement._nearest_volume_faces

    def counted(*args):
        calls.append(True)
        return nearest(*args)

    monkeypatch.setattr(refinement, "_nearest_volume_faces", counted)
    for cap in (1.4, 4.):
        _, report = contract_volume_to_reference(target, target, voxel_spacing_um=(1, 1, 1),
                                                 max_erosion_um=cap, boundary_tolerance_um=0)
        reports.append(report)
    assert len(calls) == 2 + 3
    for report in reports:
        assert report["selected_radius_um"] == 0.
        assert report["score_curve_complete"]
