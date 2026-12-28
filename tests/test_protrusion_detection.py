import numpy as np
import pytest
from scipy import ndimage as ndi

from qlivecell import compute_local_thickness, detect_protrusions


def full_grid(original, reference, spacing, max_radius, min_body_distance):
    radius = compute_local_thickness(original, spacing=spacing)
    expected = original & np.isfinite(radius) & (radius < max_radius)
    if min_body_distance is not None:
        expected &= ~reference
        if min_body_distance > 0:
            distance = ndi.distance_transform_edt(~reference, sampling=spacing)
            expected &= distance >= min_body_distance
    return expected


def line_and_reference():
    original = np.zeros((3, 5), dtype=bool)
    original[1, 1:4] = True
    reference = np.zeros_like(original)
    reference[1, 1] = True
    return original, reference


@pytest.mark.parametrize("as_reference", [False, True])
@pytest.mark.parametrize("invalid", [
    [[True]], np.zeros((3, 5), np.uint8), np.ma.array(np.zeros((3, 5), dtype=bool)),
])
def test_mask_type_is_checked_for_both_inputs(as_reference, invalid):
    a, b = line_and_reference()
    if as_reference:
        b = invalid
    else:
        a = invalid
    with pytest.raises(TypeError, match="unmasked Boolean NumPy"):
        detect_protrusions(a, b, spacing=(1., 1.), max_radius=2., min_body_distance=None)


@pytest.mark.parametrize("first, second", [
    ((2, 4), (4, 2)), ((2, 4), (1, 2, 4)), ((4,), (4,)), ((1, 2, 3, 4), (1, 2, 3, 4)),
])
def test_masks_require_aligned_yx_or_zyx_shape(first, second):
    with pytest.raises(ValueError, match="same native YX or ZYX shape"):
        detect_protrusions(np.zeros(first, bool), np.zeros(second, bool),
                           spacing=(1., 1.), max_radius=2., min_body_distance=None)


@pytest.mark.parametrize("name", ["max_radius", "min_body_distance"])
@pytest.mark.parametrize("value, error", [
    (True, TypeError), (np.bool_(False), TypeError), ("2", TypeError), (2j, TypeError),
    (-1, ValueError), (np.nan, ValueError), (np.inf, ValueError), (10**400, ValueError),
])
def test_explicit_distance_threshold_validation(name, value, error):
    a, b = line_and_reference()
    thresholds = dict(max_radius=2., min_body_distance=0.)
    thresholds[name] = value
    with pytest.raises(error, match=name):
        detect_protrusions(a, b, spacing=(1., 1.), **thresholds)


def test_none_is_only_permitted_for_clearance():
    a, b = line_and_reference()
    with pytest.raises(TypeError, match="max_radius"):
        detect_protrusions(a, b, spacing=(1., 1.), max_radius=None, min_body_distance=None)


@pytest.mark.parametrize("spacing, error", [
    ([1.], ValueError), ((1., 0.), ValueError), ((True, 1.), TypeError), ((1., np.nan), ValueError),
])
def test_spacing_uses_local_thickness_validation(spacing, error):
    a, b = line_and_reference()
    with pytest.raises(error, match="spacing"):
        detect_protrusions(a, b, spacing=spacing, max_radius=2., min_body_distance=0.)


@pytest.mark.parametrize("minimum, expected", [
    (None, [1, 2, 3]), (0., [2, 3]), (1., [2, 3]), (2., [3]), (2.1, []),
])
def test_none_zero_and_positive_screening_with_inclusive_clearance(minimum, expected):
    a, b = line_and_reference()
    mask, report = detect_protrusions(a, b, spacing=[1, 1], max_radius=1.5,
                                      min_body_distance=minimum)
    wanted = np.zeros_like(a)
    wanted[1, expected] = True
    np.testing.assert_array_equal(mask, wanted, strict=True)
    assert report == {
        "spacing": (1., 1.), "max_radius": 1.5, "min_body_distance": minimum,
        "original_size": 3, "reference_size": 1, "undefined_thickness_count": 0,
        "thickness_qualified_size": 3, "candidate_size": len(expected),
    }


@pytest.mark.parametrize("maximum, count", [
    (0., 0), (np.nextafter(1., -np.inf), 0), (1., 0), (np.nextafter(1., np.inf), 3),
])
def test_thickness_ceiling_is_strict(maximum, count):
    a, b = line_and_reference()
    mask, report = detect_protrusions(a, b, spacing=(1., 1.), max_radius=maximum,
                                      min_body_distance=None)
    assert mask.sum() == report["candidate_size"] == count


@pytest.mark.parametrize("offset, length", [((1, 0, 0), 1.8), ((0, 1, 0), .6), ((0, 0, 1), .9)])
def test_anisotropic_clearance_uses_exact_inclusive_distance(offset, length):
    a = np.zeros((4, 5, 6), bool)
    b = np.zeros_like(a)
    b[0, 0, 0] = True
    a[offset] = True
    for clearance, expected in ((np.nextafter(length, -np.inf), True),
                                (length, True), (np.nextafter(length, np.inf), False)):
        mask, _ = detect_protrusions(a, b, spacing=(1.8, .6, .9), max_radius=1.,
                                     min_body_distance=clearance)
        assert bool(mask[offset]) == expected


@pytest.mark.parametrize("clearance", [0., 1.])
@pytest.mark.parametrize("empty_original", [False, True])
def test_active_screening_rejects_an_empty_reference(clearance, empty_original):
    a, b = line_and_reference()
    b[:] = False
    if empty_original:
        a[:] = False
    with pytest.raises(ValueError, match="reference_mask must contain foreground"):
        detect_protrusions(a, b, spacing=(1., 1.), max_radius=2., min_body_distance=clearance)


def test_disabled_screening_accepts_an_empty_reference():
    a, b = line_and_reference()
    b[:] = False
    mask, report = detect_protrusions(a, b, spacing=(1., 1.), max_radius=2.,
                                      min_body_distance=None)
    np.testing.assert_array_equal(mask, a, strict=True)
    assert report["reference_size"] == 0


@pytest.mark.parametrize("clearance", [None, 0., 1.])
def test_field_filling_original_has_undefined_thickness(clearance):
    a, b = line_and_reference()
    a[:] = True
    mask, report = detect_protrusions(a, b, spacing=(1., 1.), max_radius=100.,
                                      min_body_distance=clearance)
    assert not mask.any()
    assert report["undefined_thickness_count"] == a.size
    assert report["thickness_qualified_size"] == report["candidate_size"] == 0


def test_empty_original_has_no_undefined_measurements():
    a, b = line_and_reference()
    a[:] = False
    mask, report = detect_protrusions(a, b, spacing=(1., 1.), max_radius=2.,
                                      min_body_distance=1.)
    np.testing.assert_array_equal(mask, a, strict=True)
    assert report["original_size"] == report["undefined_thickness_count"] == 0


def test_an_empty_grid_keeps_the_native_shape_with_screening_disabled():
    a = np.zeros((4, 0, 5), dtype=bool)
    mask, report = detect_protrusions(a, a, spacing=(2., .6, .7), max_radius=2.,
                                      min_body_distance=None)
    assert mask.shape == a.shape and mask.dtype == np.bool_
    assert report["original_size"] == report["candidate_size"] == 0


@pytest.mark.parametrize("clearance", [0., 1.])
def test_field_filling_reference_has_no_exterior(clearance):
    a, _ = line_and_reference()
    mask, report = detect_protrusions(a, np.ones_like(a), spacing=(1., 1.), max_radius=2.,
                                      min_body_distance=clearance)
    assert not mask.any()
    assert report["thickness_qualified_size"] == 3


@pytest.mark.parametrize("spacing", [(.6, .9), (1.8, .6, .9)])
@pytest.mark.parametrize("clearance", [None, 0., 1.2, 9.])
def test_native_edge_and_crop_match_full_grid(spacing, clearance):
    shape = (33, 54) if len(spacing) == 2 else (12, 31, 49)
    a = np.zeros(shape, bool)
    b = np.zeros_like(a)
    a[..., :8, :8] = True
    a[..., 3:5, 7:18] = True
    a[..., 5:7, 9:19] = True
    if a.ndim == 3:
        a[3:-1] = False
    b[..., 3:7, 3:8] = True
    b[..., -3, -4] = True
    mask, _ = detect_protrusions(a, b, spacing=spacing, max_radius=2.,
                                 min_body_distance=clearance)
    np.testing.assert_array_equal(mask, full_grid(a, b, spacing, 2., clearance))


def test_read_only_strided_and_shared_backing_arrays_remain_unchanged():
    source = np.zeros((16, 31), bool)
    source[2:10, 3:21] = True
    a = source[::-2, ::-2]
    b = source[1::2, ::2]
    assert np.shares_memory(a, b)
    before = source.copy()
    a.setflags(write=False)
    b.setflags(write=False)
    wanted = full_grid(a, b, (.6, .9), 2., 1.4)
    mask, _ = detect_protrusions(a, b, spacing=(.6, .9), max_radius=2.,
                                 min_body_distance=1.4)
    np.testing.assert_array_equal(mask, wanted, strict=True)
    np.testing.assert_array_equal(source, before)
    assert not np.shares_memory(mask, source)


def test_large_unit_distances_match_direct_reference_center_comparison():
    a = np.ones((4, 7), bool)
    a[-1, -3:] = False
    b = ~a
    spacing = np.array((.6, .9)) * 1e120
    foreground = np.argwhere(a)
    background = np.argwhere(b)
    offsets = (foreground[:, None] - background[None, :]) * spacing
    distances = np.sqrt(np.min(np.sum(offsets**2, axis=2), axis=1))
    for minimum in (1.8e120, 2.4e120, 3.2e120):
        wanted = np.zeros_like(a)
        wanted[tuple(foreground.T)] = distances >= minimum
        mask, _ = detect_protrusions(a, b, spacing=spacing, max_radius=9e120,
                                     min_body_distance=minimum)
        np.testing.assert_array_equal(mask, wanted)
