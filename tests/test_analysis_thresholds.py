import numpy as np
import pytest
from scipy.signal import argrelextrema
from scipy.stats import norm
from sklearn.neighbors import KernelDensity
from skimage.filters import threshold_otsu

from qlivecell.analysis import gmm_threshold, kde_threshold, otsu_threshold, percentile_threshold


def test_linear_kde_matches_project_workflow():
    rng = np.random.default_rng(591)
    values = np.r_[rng.normal(12, 3, 250), rng.normal(59, 8, 900)]
    grid = np.arange(0, values.max(), .5)
    density = np.exp(KernelDensity(kernel="linear", bandwidth=15).fit(values[:, None]).score_samples(grid[:, None]))
    minima = argrelextrema(density, np.less)[0]
    actual = kde_threshold(values, bandwidth=15, grid=grid, selection="first")
    np.testing.assert_array_equal(actual["density"], density)
    assert actual["threshold"] == grid[minima[0]]
    assert not np.shares_memory(actual["values"], values)


def test_kde_multimodality_and_explicit_selection():
    values = np.repeat([10, 30, 50], 25)
    grid = np.linspace(0, 60, 481)
    result = kde_threshold(values, bandwidth=3, grid=grid)
    assert result["status"] == "ambiguous"
    assert result["threshold"] is None
    np.testing.assert_array_equal(result["candidates"], [20, 40])
    assert kde_threshold(values, bandwidth=3, grid=grid, selection="first")["threshold"] == 20
    assert kde_threshold(values, bandwidth=100, kernel="gaussian", grid=grid)["threshold"] is None


def test_gmm_weighted_crossing_and_determinism():
    rng = np.random.default_rng(669)
    values = np.r_[rng.normal(20, 3, 120), rng.normal(40, 4, 540)]
    a = gmm_threshold(values, criterion="intersection")
    b = gmm_threshold(values, criterion="intersection")
    assert a["status"] == "ok"
    np.testing.assert_array_equal(a["density"], b["density"])
    np.testing.assert_array_equal(a["candidates"], b["candidates"])
    weighted_pdf = norm.pdf(a["threshold"], a["means"], a["standard_deviations"]) * a["weights"]
    assert weighted_pdf[0] == pytest.approx(weighted_pdf[1])
    assert not np.isclose(*(weighted_pdf / a["weights"]))
    valley = gmm_threshold(values)
    assert valley["threshold"] != a["threshold"]
    assert valley["threshold"] in valley["grid"]


def test_gmm_abstains_when_fit_is_unimodal():
    probabilities = (np.arange(1000) + .5) / 1000
    values = norm.ppf(probabilities)
    assert gmm_threshold(values, criterion="intersection")["status"] == "no_valley"


@pytest.mark.parametrize("function,kwargs", [(kde_threshold, {"bandwidth": 1}),
                                             (gmm_threshold, {}), (otsu_threshold, {})])
def test_insufficient_and_constant_distributions(function, kwargs):
    for values, status in [([], "insufficient_samples"), ([2], "insufficient_samples"), ([4] * 8, "constant")]:
        result = function(values, **kwargs)
        assert result["threshold"] is None
        assert result["status"] == status


def test_histogram_and_percentile_references():
    values = np.array([1., 1.2, 1.8, 2.5, 6., 6.1, 8.])
    assert otsu_threshold(values, nbins=31)["threshold"] == threshold_otsu(values, nbins=31)
    assert percentile_threshold(values, 40)["threshold"] == np.percentile(values, 40)
    assert percentile_threshold([4], 0)["threshold"] == 4
    assert percentile_threshold([], 100)["threshold"] is None


@pytest.mark.parametrize("values", [[0, np.nan], [1, np.inf], [[1, 2]], ["2", "3"], np.ma.array([1], mask=True)])
def test_invalid_samples(values):
    with pytest.raises((ValueError, TypeError)):
        otsu_threshold(values)
