from numbers import Integral

import numpy as np
from scipy.ndimage import median_filter

from .illumination import _check_counts


def check_stripe_args(args):
    """Resolve the direction and baseline window for additive stripe removal.

    Parameters
    ----------
    args : dict
        Unresolved settings using `stripe_removal` parameters.

    Returns
    -------
    dict
        Independent settings with the direction and radius.

    Raises
    ------
    ValueError
        If the configuration is invalid.
    """
    unknown = args.keys() - {"method", "scope", "direction", "radius"}
    if unknown:
        raise ValueError(f"Unknown stripe_removal arguments: {unknown!r}.")
    if args.get("scope") != "plane":
        raise ValueError("stripe_removal requires scope='plane'.")
    direction = args.get("direction")
    if direction not in ("X", "Y"):
        raise ValueError("stripe_removal direction must be 'X' or 'Y'.")
    radius = args.get("radius")
    if not isinstance(radius, Integral) or isinstance(radius, bool) or radius < 1:
        raise ValueError("stripe_removal radius must be a positive integer in pixels.")
    return dict(method="stripe_removal", scope="plane", direction=direction, radius=int(radius))


def stripe_removal(image, direction, radius):
    """Subtract narrow, axis-aligned additive scan offsets from each plane.

    Parameters
    ----------
    image : numpy.ndarray
        Finite CYX plane or ZCYX observation sampled on its native
        grid. Integer values must be exactly convertible to float64.
    direction : {"X", "Y"}
        Axis parallel to the stripes. "X" estimates one offset per
        row. "Y" estimates one offset per column. Planes and channels
        are processed separately.
    radius : int
        Positive half-width in pixels of the baseline median filter
        perpendicular to the stripes. It must be smaller than the
        number of samples in that direction if there are at least
        two samples. The window uses nearest-edge boundary extension.

    Returns
    -------
    numpy.ndarray
        Independent float64 image of the same shape. Signed
        values and native intensity units are retained.

    Raises
    ------
    ValueError
        If the layout, radius or intensity values are invalid.
    TypeError
        If the dtype is unsupported.
    FloatingPointError
        If profile or residual arithmetic overflows.

    Notes
    -----
    Estimate a profile with the median along each scan line. The
    removed offset is the difference of this profile from its
    median-filtered baseline. This assumes the artifact is additive,
    spans the image along the chosen axis and is narrow across it.
    True aligned structures that dominate a line can be suppressed.
    Multiplicative shadows or oblique artifacts need other methods.
    Native pixels are unchanged, with a plane-sized median workspace
    and two line profiles in addition to the output.

    Examples
    --------
    Use `{"method": "stripe_removal", "scope": "plane", "direction": "X",
    "radius": 4}` for short runs of horizontal line offsets.
    """
    if image.ndim not in (3, 4):
        raise ValueError("stripe_removal requires a CYX plane or ZCYX observation.")
    _check_counts(image)
    transposed = direction == "Y"
    stack = image.swapaxes(-2, -1) if transposed else image
    if stack.shape[-2] == 1:
        return image.astype(np.float64)
    if stack.shape[-2] <= radius:
        raise ValueError("stripe_removal radius must be smaller than the number of perpendicular samples.")
    output = np.empty(stack.shape, dtype=np.float64)
    for index in np.ndindex(stack.shape[:-2]):
        with np.errstate(over="raise", invalid="raise"):
            plane = stack[index].astype(np.float64, copy=False)
            profile = np.median(plane, axis=-1)
            baseline = median_filter(profile, size=2 * radius + 1, mode="nearest")
            profile -= baseline
            np.subtract(plane, profile[:, None], out=output[index])
    return output.swapaxes(-2, -1) if transposed else output
