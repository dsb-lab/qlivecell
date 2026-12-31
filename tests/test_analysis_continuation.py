import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.stats import norm

from qlivecell.analysis import boundary_bands, gmm_threshold, inner_regions, kde_threshold, measure_instances, outer_regions


def distribution(case):
    rng = np.random.default_rng(8149)
    if case == "unequal":
        return np.r_[rng.normal(3, .45, 80), rng.normal(9, .65, 500)]
    if case == "overlapping":
        return np.r_[rng.normal(3, 1, 420), rng.normal(7, 1.3, 670)]
    if case == "narrow":
        return np.r_[rng.normal(3, .03, 600), rng.normal(8, .04, 360)]
    return norm.ppf((np.arange(1000) + .5) / 1000)


@pytest.mark.filterwarnings("ignore:underflow encountered:RuntimeWarning")
@pytest.mark.parametrize("case", ["unequal", "overlapping", "narrow", "unimodal"])
@pytest.mark.parametrize("multiplier,offset", [(1e-6, -2e-6), (0.001, 0), (1e6, 3e7), (1, 1e5)])
def test_gmm_affine_invariance(case, multiplier, offset):
    values = distribution(case)
    given = values * multiplier + offset
    source = given.copy()
    # Broad enough to see both exterior tails of each fit. The fine grid also
    # resolves very narrow populations for numerical integration.
    grid = np.linspace(values.min() - 3, values.max() + 3, 3001)
    original = gmm_threshold(values, criterion="intersection", grid=grid)
    revised = gmm_threshold(given, criterion="intersection", grid=grid * multiplier + offset)
    assert original["status"] == revised["status"]
    assert original["status"] == ("no_valley" if case == "unimodal" else "ok")
    for key in ("grid", "means", "peaks", "valleys", "intersections", "candidates"):
        np.testing.assert_allclose((revised[key] - offset) / multiplier, original[key], atol=2e-8, rtol=2e-8)
    for key in ("standard_deviations",):
        np.testing.assert_allclose(revised[key] / multiplier, original[key], atol=1e-8, rtol=1e-8)
    np.testing.assert_allclose(revised["weights"], original["weights"], atol=1e-8, rtol=1e-8)
    for key in ("component_densities", "density"):
        np.testing.assert_allclose(revised[key] * multiplier, original[key], atol=2e-8, rtol=2e-8)
    if case == "unimodal":
        assert revised["threshold"] is None
    else:
        assert (revised["threshold"] - offset) / multiplier == pytest.approx(original["threshold"], abs=2e-8)
        x = revised["threshold"]
        density = norm.pdf(x, loc=revised["means"], scale=revised["standard_deviations"]) * revised["weights"]
        assert density[0] == pytest.approx(density[1], rel=2e-8)
    np.testing.assert_allclose(trapezoid(revised["component_densities"], revised["grid"], axis=1),
                               revised["weights"], atol=2e-5)
    assert trapezoid(revised["density"], revised["grid"]) == pytest.approx(1, abs=2e-5)
    np.testing.assert_array_equal(given, source)


@pytest.mark.parametrize("multiplier", [1e-120, 1e-6, 1e6, 1e120])
def test_gmm_automatic_grid_and_valley_stay_in_original_units(multiplier):
    values = distribution("unequal")
    original = gmm_threshold(values)
    result = gmm_threshold(values * multiplier)
    assert result["status"] == original["status"] == "ok"
    np.testing.assert_allclose(result["grid"] / multiplier, original["grid"])
    np.testing.assert_allclose(result["density"] * multiplier, original["density"])
    np.testing.assert_allclose(result["valleys"] / multiplier, original["valleys"])
    assert result["threshold"] in result["grid"]
    assert result["grid"][0] == (values * multiplier).min()
    assert result["grid"][-1] == (values * multiplier).max()


def test_gmm_diagnostic_density_deterministic_and_unrepresentable_grid():
    values = distribution("narrow")
    a = gmm_threshold(values, random_state=10)
    b = gmm_threshold(values, random_state=10)
    for key in ("density", "means", "standard_deviations", "intersections"):
        np.testing.assert_array_equal(a[key], b[key])
    adjacent = np.ones(8)
    adjacent[-4:] = np.nextafter(1., 2.)
    result = gmm_threshold(adjacent)
    assert result["status"] == "fit_failed"
    assert result["threshold"] is None


def test_kde_strict_and_flat_valleys_are_explicit():
    samples = np.repeat([10, 30, 50], 25)
    grid = np.linspace(0, 60, 481)
    exact = kde_threshold(samples, bandwidth=3, grid=grid, minimum_mode="strict")
    plateau = kde_threshold(samples, bandwidth=3, grid=grid, minimum_mode="plateau")
    np.testing.assert_array_equal(exact["density"], plateau["density"])
    assert exact["status"] == "no_threshold"
    assert exact["threshold"] is None
    assert plateau["status"] == "ambiguous"
    np.testing.assert_array_equal(plateau["candidates"], [20, 40])
    assert kde_threshold(samples, bandwidth=3, grid=grid, selection="first")["threshold"] == 20
    assert kde_threshold(samples, bandwidth=3, grid=grid, selection="first", minimum_mode="strict")["threshold"] is None
    with pytest.raises(ValueError, match="minimum_mode"):
        kde_threshold(samples, bandwidth=3, minimum_mode="first")


def test_kde_strict_isolated_valleys_and_unimodality():
    values = np.repeat([10, 30, 50], [30, 20, 38])
    grid = np.linspace(0, 60, 481)
    strict = kde_threshold(values, bandwidth=5, kernel="gaussian", grid=grid, minimum_mode="strict")
    assert strict["status"] == "ambiguous"
    assert strict["threshold"] is None
    assert len(strict["candidates"]) == 2
    for candidate in strict["candidates"]:
        pos = np.flatnonzero(grid == candidate)[0]
        u = strict["density"]
        assert u[pos] < u[pos-1] and u[pos] < u[pos+1]
    result = kde_threshold(values, bandwidth=50, kernel="gaussian", grid=grid, minimum_mode="strict")
    assert result["threshold"] is None and len(result["peaks"]) == 1


@pytest.mark.parametrize("ownership", ["conservative", "nearest"])
@pytest.mark.parametrize("nested", [False, True])
def test_cavity_and_unlabelled_excluded_geometry(ownership, nested):
    labels = np.zeros((15, 16), np.uint64)
    labels[3:12, 4:13] = 2**64 - 2
    labels[4:11, 5:12] = 0
    if nested:
        labels[7, 8] = 2**53 + 1
    original = labels.copy()
    allowed = outer_regions(labels, 3, ownership=ownership)
    outside = outer_regions(labels, 3, ownership=ownership, exclude_cavities=True)
    assert np.count_nonzero(allowed[4:11, 5:12]) > 0
    assert not outside[4:11, 5:12].any()
    assert outside[2, 8] == 2**64 - 2
    assert not outside[labels != 0].any()
    assert outside.dtype == labels.dtype
    np.testing.assert_array_equal(labels, original)
    np.testing.assert_array_equal(outer_regions(labels, 3, ownership=ownership, exclude_cavities=False), allowed)


def test_diagonal_and_open_concavity_use_full_connectivity():
    labels = np.zeros((9, 9), int)
    labels[2:7, 2:7] = 3
    labels[3:6, 3:6] = 0
    # No face exit. The corner of the cavity reaches outside diagonally.
    labels[2, 2] = 0
    region = outer_regions(labels, 2, exclude_cavities=True)
    assert region[3, 3] == 3
    labels[2, 2] = 3
    assert outer_regions(labels, 2, exclude_cavities=True)[3, 3] == 0
    labels[2, 4] = 0
    assert outer_regions(labels, 2, exclude_cavities=True)[3, 3] == 3


def test_union_of_neighboring_labels_can_close_a_cavity():
    labels = np.zeros((11, 11), int)
    labels[2:9, 2:9] = 1
    labels[3:8, 3:8] = 0
    labels[2, 2:9] = 2
    # ID 1 alone has an open top. ID 2 seals the joint background.
    assert outer_regions(labels, 2, exclude_cavities=True)[4, 4] == 0
    labels[2, 4:7] = 0
    assert outer_regions(labels, 2, exclude_cavities=True)[4, 4] == 1


@pytest.mark.parametrize("tunnel", [False, True])
def test_axial_connection_controls_anisotropic_shells(tunnel):
    labels = np.zeros((7, 13, 14), np.uint64)
    labels[1:6, 2:11, 2:12] = 2**64 - 1
    labels[2:5, 3:10, 3:11] = 0
    if tunnel:
        labels[:3, 6, 6] = 0
    spacing = (3, .75, .5)
    outside = outer_regions(labels, 1, spacing=spacing, exclude_cavities=True)
    assert outside[3, 3, 3] == ((2**64 - 1) if tunnel else 0)
    assert outside[3, 2, 1] == 2**64 - 1
    exclude = np.zeros_like(labels, dtype=bool)
    exclude[3, 2, 1] = True
    outer = outer_regions(labels, 1, spacing=spacing, exclude_mask=exclude, exclude_cavities=True)
    border = boundary_bands(labels, .75, 1, spacing=spacing, exclude_mask=exclude, exclude_cavities=True)
    assert outer[3, 2, 1] == 0
    np.testing.assert_array_equal(border, inner_regions(labels, .75, spacing=spacing) + outer)


def test_empty_and_singleton_spatial_topology():
    labels = np.ones((1, 5, 5), np.uint16)
    labels[0, 2, 2] = 0
    assert outer_regions(labels, 1, exclude_cavities=True)[0, 2, 2] == 1
    assert outer_regions(labels[0], 1, exclude_cavities=True)[2, 2] == 0
    assert not outer_regions(labels[:, :0], 1, exclude_cavities=True).size
    assert not boundary_bands(np.zeros((3, 5), np.uint16), 1, 1, exclude_cavities=np.bool_(True)).any()
    with pytest.raises(TypeError, match="exclude_cavities"):
        outer_regions(labels, 1, exclude_cavities=1)


@pytest.mark.parametrize("axes,distances,faces,scalar,contact", [
    ("zyx", (0., 1., 0.), ((0., 0.), (4., 1.), (0., 6.)), 0., True),
    ("y", (1.,), ((4., 1.),), 1., False),
    ("xy", (1., 0.), ((4., 1.), (0., 6.)), 0., True),
])
def test_per_axis_borders_selected_native_order(axes, distances, faces, scalar, contact):
    labels = np.zeros((1, 8, 10), np.uint64)
    labels[:, 4:7, 0:7] = 2**64 - 2
    labels.flags.writeable = False
    options = dict(spacing=(3, 1, 2), border_axes=axes)
    props = ("border_distance", "border_contact", "border_axis_distances", "border_face_distances")
    row = measure_instances(labels[:, :, :], properties=props, **options)[2**64 - 2]
    assert row["border_axis_distances"] == distances
    assert row["border_face_distances"] == faces
    assert row["border_distance"] == scalar
    assert row["border_contact"] == contact
    default = measure_instances(labels, **options)[2**64 - 2]
    assert "border_axis_distances" not in default and "border_face_distances" not in default
    assert default["border_distance"] == scalar
    assert list(default)[3:8] == ["bbox", "border_distance", "border_contact", "extent", "aspect_ratio"]


def test_per_face_distances_noncontiguous_2d_and_anisotropic():
    labels = np.zeros((8, 10), int)
    labels[1:3, 0:7] = 5
    source = labels[:, ::-1]
    coords = np.argwhere(source == 5)
    spacings = (0.7, 0.21)
    expected = tuple((coords[:, i].min() * step, (source.shape[i] - 1 - coords[:, i].max()) * step)
                     for i, step in enumerate(spacings))
    row = measure_instances(source, spacing=spacings, properties="border_face_distances")[5]
    assert row["border_face_distances"] == expected
    assert measure_instances(source[:0], properties="border_axis_distances") == {}
