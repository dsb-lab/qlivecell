"""Exact local thickness on native binary masks."""

from numbers import Real

import numpy as np
from scipy import ndimage as ndi


def compute_local_thickness(mask, *, spacing):
    """Measure the largest covering digital ball radius at each foreground site.

    Parameters
    ----------
    mask : numpy.ndarray
        Unmasked Boolean YX or ZYX array. True marks foreground. Read-only and
        strided masks are accepted and remain unchanged.
    spacing : tuple, list or numpy.ndarray
        One finite, strictly positive spacing per native axis in YX or ZYX
        order, including singleton axes. All spacings use the same distance
        unit, such as micrometres.

    Returns
    -------
    thickness : numpy.ndarray
        Independent float64 array of the original shape. Foreground values
        are radii in the supplied distance unit. Background is zero. An
        empty mask returns zeros. A nonempty mask filling the acquired field
        returns NaN everywhere because no observed background bounds a radius.

    Raises
    ------
    TypeError
        If the input mask or spacing has an unsupported type. Boolean
        spacings are rejected.
    ValueError
        If the mask rank or spacing length is invalid, spacing is
        nonpositive or nonfinite, or physical squared distances or relative
        axis scales on a mixed field exceed the usable float64 range.

    Notes
    -----
    The interior Euclidean distance transform gives the maximum open ball
    radius at every foreground voxel center. A ball covers sites at distances
    strictly smaller than its radius. For each distinct interior EDT radius,
    a second EDT measures the nearest center that can accommodate that ball.
    The largest covering radius is assigned at each foreground site. This
    measures sampled geometry using float64 distances and no interpolation.
    A common power-of-two scale keeps the EDT feature transform in a
    numerically usable range. The returned radii are in the original units.

    Only acquired background voxel centers are used. Balls at acquisition
    edges can extend beyond the observed field. Any unobserved background
    cannot constrain their radii. Distance-transform memory is limited to the
    foreground bounding box with one acquired background layer where available.
    The returned array still covers the full grid. Runtime grows with crop
    size and the number of distinct interior radii.

    Examples
    --------
    >>> mask = np.zeros((5, 5), dtype=bool)
    >>> mask[1:4, 1:4] = True
    >>> thickness = compute_local_thickness(mask, spacing=(0.5, 0.5))
    >>> float(thickness[1, 2])
    1.0
    """
    if (not isinstance(mask, np.ndarray) or np.ma.isMaskedArray(mask)
            or mask.dtype != np.bool_):
        raise TypeError("mask must be an unmasked Boolean NumPy array.")
    if mask.ndim not in (2, 3):
        raise ValueError("mask must have YX or ZYX dimensions.")
    if not isinstance(spacing, (tuple, list, np.ndarray)) or np.ma.isMaskedArray(spacing):
        raise TypeError("spacing must be a sequence of real numbers.")
    if ((isinstance(spacing, np.ndarray) and spacing.ndim != 1)
            or len(spacing) != mask.ndim):
        raise ValueError("spacing must contain one value per native axis.")

    values = []
    for value in spacing:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError("spacing must contain real numbers.")
        try:
            value = float(value)
        except OverflowError as error:
            raise ValueError("spacing must be finite and strictly positive.") from error
        if not 0 < value < np.inf:
            raise ValueError("spacing must be finite and strictly positive.")
        values.append(value)

    mask = np.asarray(mask)
    count = np.count_nonzero(mask)
    if not count:
        return np.zeros(mask.shape, dtype=np.float64)
    if count == mask.size:
        return np.full(mask.shape, np.nan, dtype=np.float64)

    spacing = np.asarray(values, dtype=np.float64)
    steps = np.asarray(mask.shape) - 1
    active_axes = steps > 0
    _, exponent = np.frexp(spacing[active_axes].max())
    sampling = np.ones_like(spacing)
    tiny = np.finfo(np.float64).tiny
    # The feature transform uses products of distances. An exact binary
    # change of units protects those products without changing ball membership.
    with np.errstate(over="ignore", under="ignore"):
        extent_squared = np.sum((steps * spacing)**2)
        sampling[active_axes] = np.ldexp(spacing[active_axes], -exponent)
    if (not np.isfinite(extent_squared) or np.any(spacing[active_axes] < np.sqrt(tiny))
            or np.any(sampling[active_axes] < np.cbrt(tiny))):
        raise ValueError("spacing and mask shape exceed the usable float64 distance range.")

    region = []
    for axis, extent in enumerate(mask.shape):
        other_axes = tuple(i for i in range(mask.ndim) if i != axis)
        occupied = np.flatnonzero(mask.any(axis=other_axes))
        region.append(slice(max(0, occupied[0] - 1), min(extent, occupied[-1] + 2)))
    region = tuple(region)

    target = mask[region]
    depth = ndi.distance_transform_edt(target, sampling=sampling)
    radii = np.unique(depth[target])
    thickness = np.zeros(mask.shape, dtype=np.float64)
    local = thickness[region]
    # Every foreground center covers itself at the smallest positive radius.
    local[target] = radii[0]
    outside_centers = np.empty(target.shape, dtype=bool)
    covered = np.empty_like(outside_centers)
    for radius in radii[1:]:
        np.less(depth, radius, out=outside_centers)
        np.less(ndi.distance_transform_edt(outside_centers, sampling=sampling), radius, out=covered)
        np.logical_and(covered, target, out=covered)
        np.copyto(local, radius, where=covered)
    np.ldexp(local, exponent, out=local)
    return thickness
