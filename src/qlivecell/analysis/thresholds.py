"""Exploratory one-dimensional thresholds and their diagnostics."""
from numbers import Integral

import numpy as np
from scipy.signal import find_peaks
from scipy.stats import norm

from ._labels import number


def _samples(values):
    if np.ma.isMaskedArray(values):
        raise TypeError("Select unmasked samples before estimating a threshold.")
    values = np.asarray(values)
    if values.ndim != 1 or values.dtype.kind not in "iuf":
        raise TypeError("values must be a one-dimensional sequence of real numbers.")
    values = values.astype(np.float64, copy=True)
    if not np.all(np.isfinite(values)):
        raise ValueError("values must be finite.")
    return values


def _report(method, values):
    return {"method": method, "values": values, "threshold": None, "candidates": np.empty(0), "status": "ok"}


def _sample_status(values, minimum):
    if len(values) < minimum:
        return "insufficient_samples"
    if values.min() == values.max():
        return "constant"
    return "ok"


def _evaluation_grid(values, grid, grid_size):
    if grid is None:
        if isinstance(grid_size, (bool, np.bool_)) or not isinstance(grid_size, Integral) or grid_size < 3:
            raise ValueError("grid_size must be an integer of at least three.")
        return np.linspace(values.min(), values.max(), grid_size)
    grid = _samples(grid)
    if len(grid) < 3 or np.any(grid[1:] <= grid[:-1]):
        raise ValueError("grid must contain at least three strictly increasing samples.")
    return grid


def _valleys(grid, density, prominence, *, minimum_mode="plateau"):
    peaks, _ = find_peaks(density, prominence=prominence)
    if minimum_mode == "strict":
        minima = np.flatnonzero((density[1:-1] < density[:-2]) & (density[1:-1] < density[2:])) + 1
    else:
        minima, _ = find_peaks(-density)
    if len(peaks) >= 2:
        minima = minima[(minima > peaks[0]) & (minima < peaks[-1])]
    else:
        minima = minima[:0]
    return grid[peaks], grid[minima]


def _select(report, selection):
    candidates = report["candidates"]
    if len(candidates) == 1 or (len(candidates) and selection == "first"):
        report["threshold"] = float(candidates[0])
    elif len(candidates):
        report["status"] = "ambiguous"
    elif report["status"] == "ok":
        report["status"] = "no_threshold"
    return report


def kde_threshold(values, *, bandwidth, kernel="linear", grid=None, grid_size=1024,
                  min_prominence=0, selection="unique", minimum_mode="plateau"):
    """Estimate valleys between peaks of a linear or Gaussian kernel density."""
    bandwidth = number(bandwidth, "bandwidth")
    min_prominence = number(min_prominence, "min_prominence")
    if bandwidth <= 0 or min_prominence < 0:
        raise ValueError("bandwidth must be positive and min_prominence nonnegative.")
    if kernel not in ("linear", "gaussian"):
        raise ValueError("kernel must be 'linear' or 'gaussian'.")
    if selection not in ("unique", "first"):
        raise ValueError("selection must be 'unique' or 'first'.")
    if minimum_mode not in ("plateau", "strict"):
        raise ValueError("minimum_mode must be 'plateau' or 'strict'.")
    values = _samples(values)
    report = _report("kde", values)
    report.update(bandwidth=bandwidth, kernel=kernel)
    report["status"] = _sample_status(values, 3)
    if report["status"] != "ok":
        return report

    from sklearn.neighbors import KernelDensity

    grid = _evaluation_grid(values, grid, grid_size)
    estimator = KernelDensity(kernel=kernel, bandwidth=bandwidth)
    estimator.fit(values[:, None])
    density = np.exp(estimator.score_samples(grid[:, None]))
    peaks, valleys = _valleys(grid, density, min_prominence, minimum_mode=minimum_mode)
    report.update(grid=grid, density=density, peaks=peaks, candidates=valleys)
    return _select(report, selection)


def _weighted_intersections(means, deviations, weights):
    # Solve log(w0 * N0(x)) == log(w1 * N1(x)) between the means.
    # Work in t = (x - mean0) / (mean1 - mean0) for better conditioning.
    gap = means[1] - means[0]
    if gap <= 0:
        return np.empty(0)
    a, b = .5 * (gap / deviations)**2
    constant = np.log(weights[0]) - np.log(weights[1]) + np.log(deviations[1]) - np.log(deviations[0])
    coefficients = np.array([b - a, -2 * b, b + constant])
    if not np.all(np.isfinite(coefficients)):
        return np.empty(0)
    roots = np.roots(coefficients)
    roots = roots.real[(roots.imag == 0) & (roots.real > 0) & (roots.real < 1)]
    return np.unique(means[0] + np.sort(roots) * gap)


def gmm_threshold(values, *, criterion="valley", random_state=0, n_init=5,
                  grid=None, grid_size=1024):
    """Fit two weighted Gaussian components and inspect a valley or crossing."""
    if criterion not in ("valley", "intersection"):
        raise ValueError("criterion must be 'valley' or 'intersection'.")
    if isinstance(random_state, (bool, np.bool_)) or not isinstance(random_state, Integral):
        raise TypeError("random_state must be an integer seed.")
    if not 0 <= random_state < 2**32:
        raise ValueError("random_state must be in [0, 2**32).")
    if isinstance(n_init, (bool, np.bool_)) or not isinstance(n_init, Integral) or n_init < 1:
        raise ValueError("n_init must be a positive integer.")
    values = _samples(values)
    report = _report("gmm", values)
    report.update(criterion=criterion, random_state=int(random_state), n_init=int(n_init))
    report["status"] = _sample_status(values, 4)
    if report["status"] != "ok":
        return report

    from sklearn.mixture import GaussianMixture

    # Fit with a dimensionless variance floor. Shift and scale first so
    # taking the sample mean and variance does not square large raw values.
    low, high = float(values.min()), float(values.max())
    midpoint = low / 2 + high / 2
    scale = max(high - midpoint, midpoint - low)
    scaled_values = (values - midpoint) / scale
    center = scaled_values.mean()
    spread = scaled_values.std(ddof=1)
    standardized = (scaled_values - center) / spread
    sample_sd = scale * float(spread)

    if grid is None:
        fit_grid = _evaluation_grid(standardized, None, grid_size)
        grid = midpoint + scale * (center + spread * fit_grid)
        grid[0], grid[-1] = low, high
    else:
        grid = _evaluation_grid(values, grid, grid_size)
        with np.errstate(over="ignore"):
            fit_grid = ((grid - midpoint) / scale - center) / spread
    if (not np.all(np.isfinite(grid)) or np.any(grid[1:] <= grid[:-1])
            or sample_sd <= 0 or not np.isfinite(sample_sd)):
        report["status"] = "fit_failed"
        return report

    mixture = GaussianMixture(n_components=2, random_state=int(random_state), n_init=int(n_init))
    try:
        # Responsibilities in distant Gaussian tails can underflow to zero.
        with np.errstate(under="ignore"):
            mixture.fit(standardized[:, None])
    except (ValueError, FloatingPointError):
        report["status"] = "fit_failed"
        return report
    order = np.argsort(mixture.means_[:, 0], kind="stable")
    means_z = mixture.means_[order, 0]
    deviations_z = np.sqrt(mixture.covariances_[order, 0, 0])
    weights = mixture.weights_[order]
    with np.errstate(over="ignore", under="ignore"):
        components_z = norm.pdf(fit_grid[None, :], means_z[:, None], deviations_z[:, None]) * weights[:, None]
    peaks, valleys = _valleys(grid, components_z.sum(axis=0), 0)
    means = midpoint + scale * (center + spread * means_z)
    deviations = deviations_z * sample_sd
    crossings_z = _weighted_intersections(means_z, deviations_z, weights)
    intersections = midpoint + scale * (center + spread * crossings_z)
    valleys = valleys[(means[0] < valleys) & (valleys < means[1])]
    candidates = valleys if criterion == "valley" else intersections

    # f_X(x) = f_Z(z) / sample_sd. Each component integrates to its weight.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        components = components_z / sample_sd
        density = components.sum(axis=0)
    if not np.all(np.isfinite(density)) or np.any(deviations <= 0):
        report["status"] = "fit_failed"
        return report
    report.update(grid=grid, density=density, component_densities=components, means=means,
                  standard_deviations=deviations, weights=weights, peaks=peaks,
                  valleys=valleys, intersections=intersections, candidates=candidates)
    if not mixture.converged_:
        report["status"] = "fit_not_converged"
    elif not len(valleys):
        report["status"] = "no_valley"
    else:
        return _select(report, "unique")
    return report


def otsu_threshold(values, *, nbins=256):
    """Return Otsu's two-class histogram threshold, with histogram evidence."""
    if isinstance(nbins, (bool, np.bool_)) or not isinstance(nbins, Integral) or nbins < 2:
        raise ValueError("nbins must be an integer of at least two.")
    values = _samples(values)
    report = _report("otsu", values)
    report["status"] = _sample_status(values, 2)
    if report["status"] != "ok":
        return report

    from skimage.exposure import histogram
    from skimage.filters import threshold_otsu

    counts, centers = histogram(values, nbins=int(nbins), source_range="image")
    if np.count_nonzero(counts) < 2:
        report.update(bin_centers=centers, bin_counts=counts, status="no_threshold")
        return report
    threshold = threshold_otsu(hist=(counts, centers))
    report.update(bin_centers=centers, bin_counts=counts, candidates=np.array([threshold]))
    return _select(report, "unique")


def percentile_threshold(values, percentile):
    """Return a descriptive percentile using NumPy's linear interpolation."""
    percentile = number(percentile, "percentile")
    if not 0 <= percentile <= 100:
        raise ValueError("percentile must be in [0, 100].")
    values = _samples(values)
    report = _report("percentile", values)
    report.update(percentile=percentile)
    if not len(values):
        report["status"] = "insufficient_samples"
        return report
    report["candidates"] = np.array([np.percentile(values, percentile)])
    return _select(report, "unique")
