"""Public refinement tests for optional native-grid protrusion recovery."""

import pickle

import numpy as np
import pytest
from scipy import ndimage as ndi
from scipy.spatial.distance import cdist
from skimage.segmentation import find_boundaries

from qlivecell import (
    contract_mask_to_reference,
    contract_volume_to_reference,
    detect_protrusions,
    recover_protrusions,
    refine_segmentation_to_reference,
)
from qlivecell.celltrack.core.segmentation import refinement


TARGET = 2**64 - 17
ASSIGNED = 2**63 + 53
NEIGHBOR = 2**64 - 29


def qc_control(ndim):
    """Recreate the COMB-05.0 directed control with its foreign reference branch."""
    shape = (26, 45) if ndim == 2 else (11, 26, 45)
    target = np.zeros(shape, dtype=np.uint64)
    reference = np.zeros_like(target)
    foreign = np.zeros(shape, dtype=bool)
    if ndim == 2:
        target[6:17, 5:14] = TARGET
        reference[8:15, 7:12] = ASSIGNED
        foreign[10:12, 14:41] = True
        spacing = (1., 1.)
        contraction = dict(max_erosion_px=6, boundary_tolerance_px=1.)
        recovery = dict(max_radius_px=4.2, min_body_distance_px=3., max_bridge_length_px=2.8)
    else:
        target[2:9, 6:17, 5:14] = TARGET
        reference[3:8, 8:15, 7:12] = ASSIGNED
        foreign[4:7, 10:12, 14:41] = True
        spacing = (1.5, .75, .75)
        contraction = dict(voxel_spacing_um=spacing, max_erosion_um=3., boundary_tolerance_um=.6)
        recovery = dict(max_radius_um=3.1, min_body_distance_um=2.25, max_bridge_length_um=2.8)
    target[foreign] = TARGET
    reference[foreign] = NEIGHBOR
    return target, reference, foreign, spacing, contraction, recovery


def body_control(ndim, at_border=False):
    """Choose one erosion event that exactly matches the assigned reference."""
    shape = (17, 21) if ndim == 2 else (9, 17, 21)
    original = np.zeros(shape, dtype=bool)
    box = (slice(3, 12), slice(3, 13))
    if at_border:
        box = (slice(0, 9), box[1])
    if ndim == 3:
        box = (slice(2, 7), *box)
    original[box] = True
    spacing = (1., 1.) if ndim == 2 else (1.5, .75, 1.)
    reference = ndi.distance_transform_edt(original, sampling=spacing) > min(spacing)
    contraction = (dict(max_erosion_px=1, boundary_tolerance_px=0.)
                   if ndim == 2 else dict(voxel_spacing_um=spacing, max_erosion_um=min(spacing),
                                         boundary_tolerance_um=0.))
    return original, reference, contraction


def direct_boundary(mask, reference, spacing, tolerance):
    """Evaluate native YX boundaries or all pairwise 3D exposed-face distances."""
    if mask.ndim == 2:
        boundary = find_boundaries(mask, mode="inner", connectivity=1)
        ref_boundary = find_boundaries(reference, mode="inner", connectivity=1)
        distances = cdist(np.argwhere(ref_boundary), np.argwhere(boundary))
        return float((distances.min(axis=1) <= tolerance).mean())
    geometries = []
    for image in (mask, reference):
        xyz, normals = [], []
        for axis in range(3):
            lower = np.take(image, range(image.shape[axis] - 1), axis=axis)
            upper = np.take(image, range(1, image.shape[axis]), axis=axis)
            centers = np.argwhere(lower != upper).astype(float)
            centers[:, axis] += .5
            xyz.extend(centers * spacing)
            normals.extend([axis] * len(centers))
        geometries.append((np.asarray(xyz), np.asarray(normals)))
    faces, _ = geometries[0]
    ref_faces, axes = geometries[1]
    nearest = cdist(ref_faces, faces).min(axis=1)
    dz, dy, dx = spacing
    areas = np.array([dy * dx, dz * dx, dz * dy])
    return float(areas[axes[nearest <= tolerance]].sum() / areas[axes].sum())


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("recovery_policy", ["reject", "keep"])
@pytest.mark.parametrize("contraction_policy", ["reject", "keep"])
def test_directed_archived_purity_loss_and_independent_policies(ndim, recovery_policy, contraction_policy):
    target, reference, foreign, spacing, contraction, recovery = qc_control(ndim)
    # A second unpaired target exercises only the outer contraction policy.
    other = (0,) * ndim
    target[other] = 17
    before_target = target.copy()
    before_reference = reference.copy()
    target.flags.writeable = reference.flags.writeable = False
    options = dict(pairs={TARGET: ASSIGNED}, on_failure=contraction_policy,
                   min_reference_coverage=.5, min_boundary_recall=.25, min_overlap_purity=.8)
    contracted_labels, contracted_report = refine_segmentation_to_reference(target, reference, **contraction, **options)
    output, report = refine_segmentation_to_reference(
        target, reference, **contraction, **options,
        protrusion_recovery_args={**recovery, "on_failure": recovery_policy},
    )
    row = report["instances"][TARGET]
    attempt = row["protrusion_recovery"]
    core_row = contracted_report["instances"][TARGET]
    assert pickle.dumps(row["contraction"]) == pickle.dumps(core_row["contraction"])
    assert row["qc"] == core_row["qc"]
    assert row["qc"]["overlap_purity"] == 1.
    assert attempt["proposed_qc"]["overlap_purity"] == (35/89 if ndim == 2 else 175/337)
    assert attempt["proposed_qc"]["boundary_recall"] == row["qc"]["boundary_recall"] == 1.
    assert attempt["failed_criteria"] == ["min_overlap_purity"]
    assert attempt["proposed_size"] == (92 if ndim == 2 else 344)
    assert attempt["bridge"]["added_candidate_size"] == foreign.sum()
    assert attempt["bridge"]["added_connector_size"] == 1
    assert row["output_id"] == TARGET and row["contraction_applied"]
    for key in ("reference_coverage", "original_iou", "target_touches_border",
                "reference_touches_border", "target_within_border_margin", "reference_within_border_margin"):
        assert row["qc"][key] == attempt["proposed_qc"][key]
    if recovery_policy == "reject":
        assert attempt["status"] == "rejected" and row["decision"] == "refined"
        np.testing.assert_array_equal(output, contracted_labels)
        assert row["final_size"] < attempt["proposed_size"]
    else:
        assert attempt["status"] == "accepted" and attempt["reason"] == "kept_after_failed_qc"
        assert row["decision"] == "refined_with_recovery"
        assert row["final_size"] == attempt["proposed_size"]
        assert np.all(output[foreign] == TARGET)
    assert output[other] == (17 if contraction_policy == "keep" else 0)
    assert report["instances"][17]["protrusion_recovery"]["status"] == "not_attempted"
    assert np.all((output == 0) | (output == target)) and output.dtype == target.dtype
    assert not np.shares_memory(output, target)
    np.testing.assert_array_equal(target, before_target)
    np.testing.assert_array_equal(reference, before_reference)


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("minimum", [None, .99])
@pytest.mark.parametrize("at_border", [False, True])
def test_recompute_boundary_recall_directly_including_native_edge(ndim, minimum, at_border):
    original, reference, contraction = body_control(ndim, at_border)
    units = "px" if ndim == 2 else "um"
    spacing = contraction.get("voxel_spacing_um", (1., 1.))
    result, report = refine_segmentation_to_reference(
        original.astype(np.int16), reference.astype(np.int16), **contraction, pairs={1: 1},
        min_boundary_recall=minimum, protrusion_recovery_args={
            f"max_radius_{units}": 99., f"min_body_distance_{units}": None, f"max_bridge_length_{units}": 0.,
        },
    )
    row = report["instances"][1]
    recovery = row["protrusion_recovery"]
    expected = direct_boundary(original, reference, spacing, 0.)
    assert row["qc"]["boundary_recall"] == 1.
    assert recovery["proposed_qc"]["boundary_recall"] == expected < 1.
    assert report["protrusion_recovery_args"]["on_failure"] == "reject"
    assert recovery["proposed_size"] == original.sum()
    if minimum is None:
        assert recovery["status"] == "accepted" and not recovery["failed_criteria"]
        np.testing.assert_array_equal(result > 0, original)
    else:
        assert recovery["status"] == "rejected" and recovery["failed_criteria"] == ["min_boundary_recall"]
        np.testing.assert_array_equal(result > 0, reference)


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("spacing_or_shift", [0, 2, 4])
@pytest.mark.parametrize("clearance", [0., None, 2.])
def test_sequential_full_grid_matches_joint_crop(ndim, spacing_or_shift, clearance, monkeypatch):
    target, reference, _, spacing, contraction, recovery = qc_control(ndim)
    pad = ((spacing_or_shift, 1),) * ndim
    target = np.asfortranarray(np.pad(target, pad))
    reference = np.asfortranarray(np.pad(reference, pad))
    original = target == TARGET
    body = reference == ASSIGNED
    units = "px" if ndim == 2 else "um"
    recovery[f"min_body_distance_{units}"] = clearance
    contract = contract_mask_to_reference if ndim == 2 else contract_volume_to_reference
    core, score = contract(original, body, **contraction)
    candidates, detection = detect_protrusions(original, body, spacing=spacing,
                                               max_radius=recovery[f"max_radius_{units}"],
                                               min_body_distance=clearance)
    expected, bridge = recover_protrusions(original, core, candidates, spacing=spacing,
                                           max_bridge_length=recovery[f"max_bridge_length_{units}"])
    seen = []

    def detect_crop(original, assigned, **options):
        seen.append(original.shape)
        return detect_protrusions(original, assigned, **options)

    monkeypatch.setattr(refinement, "detect_protrusions", detect_crop)
    result, report = refine_segmentation_to_reference(target, reference, pairs={TARGET: ASSIGNED},
                                                       **contraction, protrusion_recovery_args=recovery)
    assert seen and all(a < b for a, b in zip(seen[0], target.shape))
    np.testing.assert_array_equal(result == TARGET, expected)
    row = report["instances"][TARGET]
    assert pickle.dumps(row["contraction"]) == pickle.dumps(score)
    assert row["protrusion_recovery"]["detection"] == detection
    assert row["protrusion_recovery"]["bridge"] == bridge
    assert row["final_size"] == expected.sum()


@pytest.mark.parametrize("ndim", [2, 3])
def test_long_and_unreachable_candidates_do_not_change_core(ndim):
    original, assigned, contraction = body_control(ndim)
    distant = (0,) * ndim
    original[distant] = True
    units = "px" if ndim == 2 else "um"
    result, report = refine_segmentation_to_reference(
        original.astype(np.uint8), assigned.astype(np.uint8), pairs={1: 1}, **contraction,
        protrusion_recovery_args={f"max_radius_{units}": 99., f"min_body_distance_{units}": 0.,
                                  f"max_bridge_length_{units}": 0.},
    )
    recovery = report["instances"][1]["protrusion_recovery"]
    assert recovery["status"] == "unnecessary" and recovery["reason"] == "no_added_foreground"
    assert {row["reason"] for row in recovery["bridge"]["components"]} == {"no_path_to_core", "bridge_too_long"}
    assert recovery["proposed_qc"] == report["instances"][1]["qc"]
    np.testing.assert_array_equal(result > 0, assigned)


@pytest.mark.parametrize("ndim", [2, 3])
def test_no_candidates_retains_core(ndim):
    original, reference, contraction = body_control(ndim)
    units = "px" if ndim == 2 else "um"
    result, report = refine_segmentation_to_reference(
        original.astype(int), reference.astype(int), **contraction, pairs={1: 1},
        protrusion_recovery_args={f"max_radius_{units}": 0., f"min_body_distance_{units}": None,
                                  f"max_bridge_length_{units}": 100.},
    )
    recovery = report["instances"][1]["protrusion_recovery"]
    assert recovery["status"] == "unnecessary" and recovery["reason"] == "no_candidates"
    assert recovery["bridge"]["candidate_component_count"] == 0
    np.testing.assert_array_equal(result > 0, reference)


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("case", ["zero_radius", "qc", "unmatched", "ambiguous"])
def test_ineligible_targets_skip_both_recovery_calls(ndim, case, monkeypatch):
    original, assigned, contraction = body_control(ndim)
    target = original.astype(np.int32)
    reference = assigned.astype(np.int32)
    options = dict(pairs={1: 1})
    if case == "zero_radius":
        target = reference.copy()
    elif case == "qc":
        reference.flat[-1] = 1
        options["min_reference_coverage"] = 1.
    elif case == "unmatched":
        options["pairs"] = {}
    else:
        reference[assigned & (np.indices(reference.shape)[-1] < 8)] = 2
        options = dict(overlap_threshold=.5)
    units = "px" if ndim == 2 else "um"

    def unexpected(*args, **kwargs):
        pytest.fail("Recovery ran for an ineligible contraction.")

    monkeypatch.setattr(refinement, "detect_protrusions", unexpected)
    monkeypatch.setattr(refinement, "recover_protrusions", unexpected)
    result, report = refine_segmentation_to_reference(
        target, reference, **contraction, **options,
        protrusion_recovery_args={f"max_radius_{units}": 9., f"min_body_distance_{units}": None,
                                  f"max_bridge_length_{units}": 9.},
    )
    recovery = report["instances"][1]["protrusion_recovery"]
    assert recovery["status"] == ("unnecessary" if case == "zero_radius" else "not_attempted")
    assert recovery["proposed_size"] is None and recovery["bridge"] is None
    np.testing.assert_array_equal(result, target)


@pytest.mark.parametrize("ndim", [2, 3])
def test_disabled_report_is_exact_with_explicit_none(ndim):
    target, reference, _, _, contraction, _ = qc_control(ndim)
    expected, report = refine_segmentation_to_reference(target, reference, **contraction, pairs={TARGET: ASSIGNED})
    actual, explicit = refine_segmentation_to_reference(
        target, reference, **contraction, pairs={TARGET: ASSIGNED}, protrusion_recovery_args=None,
    )
    np.testing.assert_array_equal(actual, expected)
    assert pickle.dumps(explicit) == pickle.dumps(report)
    assert "protrusion_recovery_args" not in report and "protrusion_recovery" not in report["instances"][TARGET]


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("case,error,match", [
    ("list", TypeError, "mapping"), ("unknown", ValueError, "Unknown"),
    ("wrong_units", ValueError, "Unknown"), ("missing_radius", ValueError, "max_radius"),
    ("missing_clearance", ValueError, "min_body_distance"), ("missing_bridge", ValueError, "max_bridge_length"),
    ("bool", TypeError, "max_radius"), ("not_finite", ValueError, "min_body_distance"),
    ("negative", ValueError, "max_bridge_length"), ("overflow", ValueError, "max_radius"),
    ("None_radius", TypeError, "max_radius"), ("None_bridge", TypeError, "max_bridge_length"),
    ("policy_type", TypeError, "on_failure"), ("policy", ValueError, "on_failure"),
])
def test_configuration_errors_validate_even_without_objects(ndim, case, error, match):
    target, _, _, _, contraction, recovery = qc_control(ndim)
    units = "px" if ndim == 2 else "um"
    radius, clearance, bridge = (f"{name}_{units}" for name in
                                 ("max_radius", "min_body_distance", "max_bridge_length"))
    if case == "list":
        recovery = list(recovery)
    elif case == "unknown":
        recovery["spacing"] = (1.,) * ndim
    elif case == "wrong_units":
        recovery["max_radius_um" if ndim == 2 else "max_radius_px"] = 1.
    elif case.startswith("missing_"):
        recovery.pop({"missing_radius": radius, "missing_clearance": clearance, "missing_bridge": bridge}[case])
    else:
        key, value = {
            "bool": (radius, True), "not_finite": (clearance, np.nan), "negative": (bridge, -1.),
            "overflow": (radius, 10**400), "None_radius": (radius, None), "None_bridge": (bridge, None),
            "policy_type": ("on_failure", None), "policy": ("on_failure", "other"),
        }[case]
        recovery[key] = value
    empty = np.zeros_like(target)
    with pytest.raises(error, match=match):
        refine_segmentation_to_reference(empty, empty, **contraction, pairs={}, protrusion_recovery_args=recovery)


@pytest.mark.parametrize("min_purity", [None, 0.])
def test_undefined_purity_is_retained_and_only_fails_enabled_qc(min_purity):
    target = np.array([[[0, 0, 10, 10, 10, 10, 10]]])
    reference = np.array([[[20, 20, 20, 20, 0, 0, 0]]])
    result, report = refine_segmentation_to_reference(
        target, reference, pairs={10: 20}, voxel_spacing_um=(1.5, .5, .75), max_erosion_um=2.25,
        boundary_tolerance_um=0., min_overlap_purity=min_purity, on_failure="reject",
        protrusion_recovery_args={"max_radius_um": 3., "min_body_distance_um": 0., "max_bridge_length_um": 2.8},
    )
    row = report["instances"][10]
    recovery = row["protrusion_recovery"]
    assert row["qc"]["overlap_purity"] is None
    if min_purity is None:
        assert recovery["status"] == "unnecessary"
        assert recovery["proposed_qc"]["overlap_purity"] is None and not recovery["failed_criteria"]
        assert row["final_size"] == np.count_nonzero(result) == 3
    else:
        assert row["failed_criteria"] == ["min_overlap_purity"] and recovery["status"] == "not_attempted"
        assert not result.any()


@pytest.mark.parametrize("ndim", [2, 3])
def test_multiple_recovered_instances_keep_their_own_ids(ndim):
    target, reference, _, _, contraction, recovery = qc_control(ndim)
    second_id, second_ref = 53, 3007
    second_target = np.where(target == TARGET, np.uint64(second_id), np.uint64(0))
    second_reference = np.where(reference == ASSIGNED, np.uint64(second_ref), reference)
    ti = np.concatenate((target, second_target), axis=-1)[..., ::-1]
    ri = np.concatenate((reference, second_reference), axis=-1)[..., ::-1]
    result, report = refine_segmentation_to_reference(
        ti, ri, pairs={TARGET: ASSIGNED, second_id: second_ref}, **contraction,
        protrusion_recovery_args=recovery,
    )
    assert np.all((result == 0) | (result == ti))
    for label in (TARGET, second_id):
        row = report["instances"][label]
        assert row["decision"] == "refined_with_recovery"
        assert row["output_id"] == label
        assert np.count_nonzero(result == label) == row["final_size"]
