import numpy as np
import pytest

from qlivecell import compute_local_thickness


def direct_ball_oracle(mask, spacing):
    """Enumerate centers and compare their distances to acquired sites directly."""
    out = np.zeros(mask.shape, dtype=np.float64)
    foreground = np.argwhere(mask)
    if not len(foreground):
        return out
    background = np.argwhere(~mask)
    if not len(background):
        return np.full(mask.shape, np.nan, dtype=np.float64)
    for center in foreground:
        delta = (background - center) * spacing
        radius = np.sqrt(np.min(np.sum(delta**2, axis=1)))
        delta = (foreground - center) * spacing
        selected = np.sqrt(np.sum(delta**2, axis=1)) < radius
        indices = tuple(foreground[selected].T)
        out[indices] = np.maximum(out[indices], radius)
    return out


@pytest.mark.parametrize("mask, error", [
    ([[True, False]], TypeError),
    (np.ones((2, 4), dtype=np.uint8), TypeError),
    (np.ones((2, 4), dtype=float), TypeError),
    (np.ma.array(np.ones((2, 4), dtype=bool)), TypeError),
    (np.array(True), ValueError),
    (np.ones((4,), dtype=bool), ValueError),
    (np.ones((2, 4, 3, 5), dtype=bool), ValueError),
])
def test_invalid_masks(mask, error):
    with pytest.raises(error, match="mask"):
        compute_local_thickness(mask, spacing=(1, 1))


@pytest.mark.parametrize("spacing, error", [
    (None, TypeError),
    ("12", TypeError),
    (1., TypeError),
    (np.array(1.), ValueError),
    ([1.], ValueError),
    ((1., 1., 1.), ValueError),
    (np.ones((2, 1)), ValueError),
    (np.ma.array([1., 1.]), TypeError),
    ((0., 1.), ValueError),
    ((-1., 1.), ValueError),
    ((np.nan, 1.), ValueError),
    ((np.inf, 1.), ValueError),
    ((True, 1.), TypeError),
    ((1., np.bool_(False)), TypeError),
    (("1", 1.), TypeError),
    (([1.], 1.), TypeError),
    ((1 + 0j, 1.), TypeError),
    ((10**400, 1.), ValueError),
    ((1e-200, 1.), ValueError),
    ((1., 1e155), ValueError),
    ((1e-100, 1e100), ValueError),
])
def test_invalid_spacing(spacing, error):
    mask = np.zeros((4, 6), dtype=bool)
    mask[1:3, 1:4] = True
    with pytest.raises(error, match="spacing"):
        compute_local_thickness(mask, spacing=spacing)


@pytest.mark.parametrize("shape", [(0, 3), (2, 0, 3), (2, 3), (1, 9), (1, 2, 4)])
def test_empty_masks(shape):
    thickness = compute_local_thickness(np.zeros(shape, dtype=bool), spacing=[1.] * len(shape))
    assert thickness.dtype == np.float64 and thickness.shape == shape
    np.testing.assert_array_equal(thickness, np.zeros(shape))


@pytest.mark.parametrize("shape", [(1, 1), (6, 8), (1, 3, 7), (4, 5, 6)])
def test_field_filling_masks_return_undefined_radius(shape):
    mask = np.ones(shape, dtype=bool)
    thickness = compute_local_thickness(mask, spacing=[1.] * len(shape))
    assert thickness.dtype == np.float64 and thickness.shape == shape
    assert np.isnan(thickness).all()
    assert mask.all()


@pytest.mark.parametrize("spacing", [(1., 1.), (.6, .9), (1., 1., 1.), (1.8, .6, .9)])
@pytest.mark.parametrize("geometry", ["body", "branches", "cavity-disconnected", "border"])
def test_direct_digital_ball_agreement(spacing, geometry):
    shape = (15, 23) if len(spacing) == 2 else (9, 15, 23)
    coordinates = np.ogrid[tuple(slice(n) for n in shape)]
    y, x = coordinates[-2:]
    z = coordinates[0] - 4 if len(shape) == 3 else 0
    body_x = 3 if geometry == "border" else 7
    mask = (z / 3.2)**2 + ((y - 7) / 5.2)**2 + ((x - body_x) / 5.2)**2 <= 1
    if geometry == "branches":
        mask |= ((y - 7)**2 + z**2 <= 1) & (x >= 9) & (x <= 19)
        mask |= ((y - (7 + (x - 12) / 3))**2 + z**2 <= 1.4) & (x >= 12) & (x <= 20)
        mask |= ((y - (7 - (x - 13)**2 / 11))**2 + z**2 <= 1.35) & (x >= 13) & (x <= 20)
    if geometry == "cavity-disconnected":
        mask &= (y - 7)**2 + (x - 7)**2 + z**2 > 2
        mask |= (y - 8)**2 + (x - 19)**2 + z**2 <= 4
    before = mask.copy()
    actual = compute_local_thickness(mask, spacing=np.asarray(spacing))
    np.testing.assert_array_equal(actual, direct_ball_oracle(mask, spacing))
    np.testing.assert_array_equal(mask, before)
    np.testing.assert_array_equal(actual[~mask], 0.)
    assert actual.dtype == np.float64 and actual.shape == mask.shape


@pytest.mark.parametrize("spacing", [(.6, .6), (.6, .6, .6), (1.8, .6, .9)])
def test_physical_disk_and_sphere(spacing):
    shape = (13, 13) if len(spacing) == 2 else (9, 13, 15)
    coordinates = np.ogrid[tuple(slice(n) for n in shape)]
    mask = sum(((axis - (n - 1) / 2) * step)**2
               for axis, n, step in zip(coordinates, shape, spacing)) <= 2.8**2
    measured = compute_local_thickness(mask, spacing=spacing)
    np.testing.assert_array_equal(measured, direct_ball_oracle(mask, spacing))


@pytest.mark.parametrize("vertical, covered", [
    (np.nextafter(1., -np.inf), False),
    (1., False),
    (np.nextafter(1., np.inf), True),
])
def test_open_ball_excludes_sites_at_the_float64_radius(vertical, covered):
    mask = np.zeros((5, 8), dtype=bool)
    mask[1:4, 1:5] = True
    mask[2, 5:7] = True
    spacing = (vertical, 1.)
    actual = compute_local_thickness(mask, spacing=spacing)
    np.testing.assert_array_equal(actual, direct_ball_oracle(mask, spacing))
    if covered:
        assert actual[2, 5] == 2 * vertical
    else:
        assert actual[2, 5] == np.sqrt(vertical**2 + 1.)
    assert actual[2, 6] == vertical


@pytest.mark.parametrize("spacing", [(.5, .8), (1.7, .5, .8)])
def test_exact_crop_and_full_grid_with_acquired_edge(spacing):
    shape = (8, 12) if len(spacing) == 2 else (6, 8, 12)
    native = np.zeros(shape, dtype=bool)
    native[..., :6, :7] = True
    native[..., 2, 2] = False
    if len(spacing) == 3:
        native[4:] = False
    crop = tuple(slice(0, n) for n in ((7, 8) if len(spacing) == 2 else (5, 7, 8)))
    full = compute_local_thickness(native, spacing=spacing)
    local = compute_local_thickness(native[crop], spacing=spacing)
    np.testing.assert_array_equal(full[crop], local)
    np.testing.assert_array_equal(full, direct_ball_oracle(native, spacing))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_singleton_axis_uses_only_observed_background(axis):
    plane = np.ones((5, 7), dtype=bool)
    plane[3:, 5:] = False
    spacing = [.6, .9]
    spacing.insert(axis, 100.)
    actual = compute_local_thickness(np.expand_dims(plane, axis), spacing=spacing)
    expected = compute_local_thickness(plane, spacing=(.6, .9))
    np.testing.assert_array_equal(actual.squeeze(axis), expected)


def test_read_only_strided_mask_preserves_backing_array():
    backing = np.ones((7, 16, 23), dtype=bool)
    backing[::2, :6, 11:] = False
    mask = backing[::-2, ::2, ::-2]
    before = backing.copy()
    mask.setflags(write=False)
    actual = compute_local_thickness(mask, spacing=(1.8, .6, .9))
    np.testing.assert_array_equal(actual, direct_ball_oracle(mask, (1.8, .6, .9)))
    np.testing.assert_array_equal(backing, before)
    assert not np.shares_memory(actual, backing)


@pytest.mark.parametrize("scale", [1e-120, 1e120])
def test_representable_extreme_units(scale):
    mask = np.ones((4, 7), dtype=bool)
    mask[-1, -3:] = False
    spacing = (.6 * scale, .9 * scale)
    np.testing.assert_array_equal(compute_local_thickness(mask, spacing=spacing),
                                  direct_ball_oracle(mask, spacing))
