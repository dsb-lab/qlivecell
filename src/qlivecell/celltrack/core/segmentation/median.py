from fractions import Fraction
from math import isfinite
from numbers import Real

import numpy as np
from scipy.ndimage import median_filter


def check_median_args(args, voxel_size, spatial_shape, make_isotropic):
    """Resolve a centred rectangular median neighbourhood in sample units.

    Parameters
    ----------
    args : dict
        Median settings. A finite, nonnegative scalar `radius` applies
        to each spatial axis in the required `scope`. A list, tuple or
        one-dimensional array gives radii in YX order for `"plane"` or
        ZYX order for `"volume"`. `radius_units` defaults to `"um"`.
        Use `"px"` for whole native samples, meaning pixels in Y and X
        and planes in Z. `mode` is `"reflect"` (default), `"nearest"`,
        `"mirror"`, `"wrap"` or `"constant"`. Only constant mode accepts
        a finite `cval` in the input intensity units (default zero).
    voxel_size : tuple of float or None
        Resolved positive spacings in micrometres in ZYX order. Physical
        radii require spacing on each relevant axis.
    spatial_shape : tuple of int or None
        ZYX shape of the observation if known. Known singleton axes
        are left unfiltered and require no calibration.
    make_isotropic : bool
        Whether legacy Z resampling precedes preprocessing. Only
        lateral radii are supported on that resampled grid.

    Returns
    -------
    dict
        New settings with an integer radius tuple in sample units.
        Physical radii are floored after dividing each requested
        half-width by its spacing, using the supplied decimal values.
        The input configuration is unchanged.

    Raises
    ------
    ValueError
        If settings are unknown or invalid, a relevant physical axis
        lacks calibration, or a Z radius is requested on a non-singleton
        axis with legacy isotropization.
    """
    unknown = args.keys() - {"method", "radius", "radius_units", "scope", "mode", "cval"}
    if unknown:
        raise ValueError(f"Unknown median arguments: {unknown!r}.")

    scope = args.get("scope")
    if scope not in ("plane", "volume"):
        raise ValueError("median requires scope='plane' or scope='volume'.")
    axes = "YX" if scope == "plane" else "ZYX"
    units = args.get("radius_units", "um")
    if units not in ("um", "px"):
        raise ValueError("median radius_units must be 'um' or 'px'.")

    radius = args.get("radius")
    if isinstance(radius, Real) and not isinstance(radius, bool):
        radius = [radius] * len(axes)
    if (not isinstance(radius, (tuple, list, np.ndarray))
            or np.ndim(radius) != 1 or len(radius) != len(axes)):
        raise ValueError(f"median radius must be a scalar or a sequence in {axes} order.")

    mode = args.get("mode", "reflect")
    if mode not in ("reflect", "nearest", "mirror", "wrap", "constant"):
        raise ValueError(f"Unsupported median boundary mode {mode!r}.")
    cval = args.get("cval", 0)
    if "cval" in args and mode != "constant":
        raise ValueError("median cval requires mode='constant'.")
    if not isinstance(cval, Real) or isinstance(cval, bool) or not isfinite(cval):
        raise ValueError("median cval must be finite.")

    sizes = spatial_shape[-len(axes):] if spatial_shape is not None else (None,) * len(axes)
    native_radius = []
    for axis, value, spacing, size in zip(axes, radius, voxel_size[-len(axes):], sizes):
        if not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value) or value < 0:
            raise ValueError("median radius values must be finite and nonnegative.")
        if units == "px" and int(value) != value:
            raise ValueError("median radius in px must use whole samples.")
        if size == 1 or value == 0:
            native_radius.append(0)
        elif axis == "Z" and make_isotropic:
            raise ValueError("Median filtering along Z cannot be combined with make_isotropic.")
        elif units == "px":
            native_radius.append(int(value))
        else:
            if spacing is None:
                raise ValueError(f"median radius in um requires {axis} voxel_size_um for the filtered axis.")
            # Floor the decimal ratio exactly at integer boundaries.
            native_radius.append(Fraction(str(value)) // Fraction(str(spacing)))
    return dict(method="median", scope=scope, radius=tuple(native_radius), mode=mode, cval=cval)


def median(image, scope, radius, mode, cval):
    """Suppress isolated bright or dark pixels with a spatial median.

    Parameters
    ----------
    image : numpy.ndarray
        Selected model input in CYX plane or ZCYX observation order.
    scope : {"plane", "volume"}
        Plane scope filters YX independently on each Z slice. Volume scope
        filters ZYX on an observation. Neither scope filters C.
    radius : tuple of int
        Validated per-axis half-widths in native sample units, in YX or ZYX
        order. Each axis uses a centred odd size of `2 * radius + 1`.
    mode : {"reflect", "nearest", "mirror", "wrap", "constant"}
        Boundary extension on the filtered axes.
    cval : float
        Padding intensity for constant mode. For integer or boolean input
        this must be an in-range integer. For floating input it must be
        within the finite range of the input dtype and is rounded to that
        dtype before padding.

    Returns
    -------
    numpy.ndarray
        Independent array with the same shape, dtype and intensity scale.
        Float16 uses a float32 intermediate and is cast back to float16.

    Raises
    ------
    TypeError
        If the input is outside the supported boolean, integer through
        64 bits, or float16, float32 and float64 image types.
    ValueError
        If a floating input contains NaNs, a 64-bit integer exceeds the
        supported exact range, or constant padding is invalid for the dtype.

    Notes
    -----
    The input is unchanged. For an odd footprint SciPy selects a sample
    rather than interpolating one. Infinities are retained as ordered
    floating samples. NaNs are rejected because their ordering is undefined
    in SciPy's filter. SciPy ranks samples as doubles internally, so
    integer input and padding are limited to the exact contiguous integer
    range of float64, from -2**53 through 2**53. Large neighbourhoods
    can require substantial backend workspace.

    See Also
    --------
    scipy.ndimage.median_filter : Centred rectangular rank filter.
    """
    size = tuple(2 * r + 1 for r in radius)
    if scope == "plane":
        size = (1,) * (image.ndim - 2) + size
    else:
        size = (size[0], 1, *size[1:])

    dtype = image.dtype
    if dtype.kind in "bui":
        limit = 2**53
        if dtype.itemsize == 8 and (int(image.min()) < -limit or int(image.max()) > limit):
            raise ValueError("median requires 64-bit integer samples within [-2**53, 2**53].")
        if mode == "constant":
            bounds = (0, 1) if dtype.kind == "b" else (np.iinfo(dtype).min, np.iinfo(dtype).max)
            padding = int(cval)
            if padding != cval or not bounds[0] <= padding <= bounds[1] or abs(padding) > limit:
                raise ValueError("median cval must be an integer representable in the input dtype and float64's exact range.")
    elif dtype.kind == "f" and dtype.itemsize <= 8:
        if np.isnan(image.min()):
            raise ValueError("median does not support NaN pixels.")
        if mode == "constant":
            if abs(cval) > float(np.finfo(dtype).max):
                raise ValueError("median cval must be within the finite range of the input dtype.")
            cval = dtype.type(cval)
        if dtype.itemsize == 2:
            return median_filter(image.astype(np.float32), size, mode=mode, cval=cval).astype(dtype)
    else:
        raise TypeError(f"Unsupported image dtype for median: {dtype}.")
    return median_filter(image, size, mode=mode, cval=cval)
