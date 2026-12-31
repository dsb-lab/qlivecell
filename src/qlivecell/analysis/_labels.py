"""Validation and sparse indexing for native label rasters."""
from math import prod
from numbers import Integral, Real

import numpy as np


def labels_array(labels):
    if not isinstance(labels, np.ndarray) or np.ma.isMaskedArray(labels):
        raise TypeError("labels must be an unmasked NumPy array.")
    labels = np.asarray(labels)
    if labels.ndim not in (2, 3):
        raise ValueError("labels must have YX or ZYX dimensions.")
    if labels.dtype.kind not in "iu":
        raise TypeError("labels must contain integers.")
    if labels.dtype.kind == "i" and labels.size and labels.min() < 0:
        raise ValueError("labels must be nonnegative.")
    return labels


def number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    try:
        value = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be finite.") from error
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return value


def distances(spacing, shape):
    ndim = len(shape)
    if spacing is None:
        return (1.0,) * ndim
    try:
        values = tuple(spacing)
    except TypeError as error:
        raise TypeError("spacing must contain one number per axis.") from error
    if len(values) != ndim:
        raise ValueError("spacing must contain one number per axis.")
    values = tuple(number(value, "spacing") for value in values)
    if any(value <= 0 for value in values):
        raise ValueError("spacing must be strictly positive.")
    # Reject calibration for which squared sample distances or sample
    # measures underflow/overflow float64 on this grid.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        extent = (np.maximum(shape, 1) * values) ** 2
        diagonal_squared = np.sum(extent)
    sample_size = prod(values)
    if (not np.isfinite(diagonal_squared) or min(values) < np.sqrt(np.finfo(float).tiny)
            or not np.isfinite(sample_size) or sample_size < np.finfo(float).tiny):
        raise ValueError("spacing and shape exceed the usable float64 geometry range.")
    return values


def validate_connectivity(connectivity, ndim):
    if isinstance(connectivity, (bool, np.bool_)) or not isinstance(connectivity, Integral):
        raise TypeError("connectivity must be an integer.")
    if not 1 <= connectivity <= ndim:
        raise ValueError(f"connectivity must be between 1 and {ndim}.")
    return int(connectivity)


def instance_ids(values):
    ids = set()
    for value in values:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
            raise TypeError("instance IDs must be integers.")
        value = int(value)
        if not 1 <= value <= np.iinfo(np.uint64).max:
            raise ValueError("instance IDs must be positive and fit uint64.")
        ids.add(value)
    return ids


def label_sites(labels):
    """Yield each original ID and its ascending flat foreground indices."""
    flat = labels.ravel()
    sites = np.flatnonzero(flat)
    values = flat[sites]
    order = np.argsort(values, kind="stable")
    sites = sites[order]
    ids, starts = np.unique(values[order], return_index=True)
    for i, label in enumerate(ids):
        stop = starts[i + 1] if i + 1 < len(ids) else len(sites)
        yield int(label), sites[starts[i]:stop]


def _central_plane_index(planes, plane_counts, count):
    """Find the occupied plane nearest the geometric Z centroid, lowest Z on ties."""
    z_sum = sum(int(z) * int(n) for z, n in zip(planes, plane_counts))
    return min(range(len(planes)), key=lambda i: abs(int(planes[i]) * count - z_sum))


def bounding_box(coords):
    return tuple(slice(int(axis.min()), int(axis.max()) + 1) for axis in coords)


def instance_boxes(labels):
    for label, sites in label_sites(labels):
        coords = np.unravel_index(sites, labels.shape)
        yield label, bounding_box(coords)
