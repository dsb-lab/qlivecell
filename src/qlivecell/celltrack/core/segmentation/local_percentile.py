from numbers import Integral, Real

import numpy as np
from scipy.interpolate import interpn


def check_local_percentile_args(args):
    """Resolve the contextual radius and percentile normalization bounds.

    Parameters
    ----------
    args : dict
        Unresolved settings using `local_percentile_normalizer` parameters.

    Returns
    -------
    dict
        Independent settings with the radius in YX or ZYX order.

    Raises
    ------
    ValueError
        If the configuration is invalid.
    """
    unknown = args.keys() - {"method", "scope", "radius", "pmin", "pmax", "min_span"}
    if unknown:
        raise ValueError(f"Unknown local_percentile_normalizer arguments: {unknown!r}.")
    scope = args.get("scope")
    if scope not in ("plane", "volume"):
        raise ValueError("local_percentile_normalizer requires scope='plane' or scope='volume'.")
    ndim = 2 if scope == "plane" else 3
    radius = args.get("radius")
    if isinstance(radius, Integral):
        radius = (radius,) * ndim
    if (not isinstance(radius, (list, tuple)) or len(radius) != ndim
            or any(not isinstance(value, Integral) or isinstance(value, bool) or value < 1
                   for value in radius)):
        raise ValueError("local percentile radius must give positive integer lengths in YX or ZYX order.")
    pmin, pmax = args.get("pmin", 3), args.get("pmax", 99)
    if (not isinstance(pmin, Real) or not isinstance(pmax, Real)
            or isinstance(pmin, bool) or isinstance(pmax, bool) or not 0 <= pmin < pmax <= 100):
        raise ValueError("local percentile normalization requires 0 <= pmin < pmax <= 100.")
    min_span = args.get("min_span")
    if (not isinstance(min_span, Real) or isinstance(min_span, bool)
            or not np.isfinite(min_span) or min_span <= 0):
        raise ValueError("local percentile min_span must be a positive finite contrast in input units.")
    return dict(method="local_percentile_normalizer", scope=scope, radius=tuple(map(int, radius)),
                pmin=float(pmin), pmax=float(pmax), min_span=float(min_span))


def local_percentile_normalizer(image, scope, radius, pmin, pmax, min_span):
    """Normalize uneven contrast with spatially interpolated percentile bounds.

    Parameters
    ----------
    image : numpy.ndarray
        YX or CYX plane, or ZCYX observation. Accept finite Boolean,
        integer and floating intensities through 64 bits. Integer
        counts must lie in [-2**53, 2**53].
    scope : {"plane", "volume"}
        Estimate bounds on YX per plane or over ZYX for one time
        point. Process channels independently.
    radius : tuple of int
        Required positive integer context radii in native sample steps,
        in YX or ZYX order. The configuration also accepts a scalar.
        Sample percentiles at this spacing, including both endpoints
        of each axis, over windows of width up to twice the radius
        plus one. Windows overlap and are cropped at boundaries.
    pmin, pmax : float
        Ordered percentiles in [0, 100]. Defaults to 3 and 99 in the
        configuration.
    min_span : float
        Required finite positive lower limit on the local contrast
        denominator, in input units. Choose it based on the noise
        floor or the smallest contrast meaningful to the model.

    Returns
    -------
    numpy.ndarray
        Independent same-shape float64 image of dimensionless,
        unclipped normalized intensities. Constant regions map to
        zero if all local samples used in their interpolation agree.

    Raises
    ------
    ValueError
        If the layout or input intensities are invalid.
    TypeError
        If the intensity dtype is unsupported.
    FloatingPointError
        If interpolation or normalization overflows.

    Notes
    -----
    Linear interpolation between the contextual estimates avoids
    independent intensity maps abutting at tile boundaries. The
    input remains unchanged. Interpolation holds two full-sized
    bound fields for one channel region. Smaller windows can make
    noise and intensity gradients around cells more prominent.
    Compare against native intensities for quantitative interpretation.

    See Also
    --------
    scipy.interpolate.interpn : Interpolation on the percentile grid.

    Examples
    --------
    Use `{"method": "local_percentile_normalizer", "scope": "plane",
    "radius": 32, "min_span": 5}` if five native counts is the
    minimum meaningful contrast.
    """
    if scope == "plane" and image.ndim in (2, 3, 4):
        stack = image[(None,) * (4 - image.ndim)]
    elif scope == "volume" and image.ndim == 4:
        stack = image
    else:
        raise ValueError("Local percentile plane scope requires YX, CYX or ZCYX; volume scope requires ZCYX.")
    if image.dtype.kind not in "buif" or image.dtype.itemsize > 8:
        raise TypeError("Local percentile normalization requires Boolean, integer or float inputs through 64 bits.")
    if image.size == 0:
        raise ValueError("Local percentile normalization requires nonempty intensities.")
    output = np.empty(stack.shape, dtype=np.float64)
    for channel in range(stack.shape[1]):
        regions = stack[:, channel] if scope == "plane" else stack[:, channel][None]
        results = output[:, channel] if scope == "plane" else output[:, channel][None]
        for region, result in zip(regions, results):
            _normalize_region(region, radius, pmin, pmax, min_span, result)
    return output.reshape(image.shape)


def _normalize_region(region, radius, pmin, pmax, min_span, output):
    """Sample percentile pairs on a grid and normalize one spatial region.

    Parameters
    ----------
    region : numpy.ndarray
        Single-channel YX or ZYX region, left unchanged.
    radius : tuple of int
        Grid step and contextual half-width for each spatial axis.
    pmin, pmax : float
        NumPy percentile bounds.
    min_span : float
        Smallest denominator, in input intensity units.
    output : numpy.ndarray
        Preallocated same-shaped float64 destination.

    Notes
    -----
    Interpolate both bounds together. Reuse the upper field for the
    positive denominator after subtracting the lower field.
    """
    minimum, maximum = region.min(), region.max()
    if not np.isfinite(minimum) or not np.isfinite(maximum):
        raise ValueError("Local percentile normalization requires finite intensities.")
    if region.dtype.kind in "ui" and (int(minimum) < -2**53 or int(maximum) > 2**53):
        raise ValueError("Local percentile integer counts must be in [-2**53, 2**53].")
    if minimum == maximum:
        output.fill(0)
        return

    grid = []
    for length, step in zip(region.shape, radius):
        grid.append([*range(0, length - 1, step), length - 1])
    grid_shape = tuple(len(axis) for axis in grid)
    quantiles = np.empty((*grid_shape, 2), dtype=np.float64)
    with np.errstate(over="raise", invalid="raise"):
        for index in np.ndindex(grid_shape):
            window = []
            for axis, point in enumerate(index):
                center, span = grid[axis][point], radius[axis]
                window.append(slice(max(0, center - span), center + span + 1))
            samples = region[tuple(window)].astype(np.float64, copy=False)
            quantiles[index] = np.percentile(samples, (pmin, pmax))

        coordinates = tuple(np.ogrid[tuple(slice(length) for length in region.shape)])
        bounds = interpn(grid, quantiles, coordinates)
        lower, upper = bounds[..., 0], bounds[..., 1]
        upper -= lower
        np.maximum(upper, min_span, out=upper)
        np.subtract(region, lower, dtype=np.float64, out=output)
        output /= upper
