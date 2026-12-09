from math import isfinite
from numbers import Real

import numpy as np
from scipy.ndimage import gaussian_filter


def check_gaussian_args(args, voxel_size, spatial_shape, make_isotropic):
    """Validate Gaussian settings and convert sigma to spatial sample units.

    Parameters
    ----------
    args : dict
        Gaussian operation settings. A finite positive scalar `sigma` applies
        to every spatial axis in `scope`. A list, tuple or one-dimensional
        array supplies finite nonnegative sigmas in YX order for `"plane"`
        or ZYX order for `"volume"`. Scope is required. `sigma_units` is
        `"um"` by default, or `"px"` for pixels in Y and X and planes in Z.
        `truncate` is a finite positive kernel extent in standard deviations
        (default 4.0). `mode` is `"reflect"` (default), `"nearest"`, `"mirror"`,
        `"wrap"` or `"constant"`. Only constant mode accepts `cval`, a finite
        padding intensity that defaults to 0.
    voxel_size : tuple of float or None
        Resolved positive voxel sizes in micrometres, in ZYX order. Physical
        sigma requires spacing for each active spatial axis.
    spatial_shape : tuple of int or None
        Observation dimensions in ZYX order. A known singleton axis is
        unfiltered and requires no calibration. Pass None if shape is unknown.
    make_isotropic : bool
        Whether legacy Z resampling precedes preprocessing. Only lateral
        filtering is supported on that resampled grid.

    Returns
    -------
    dict
        New operation settings with a tuple of sample-unit sigmas. A zero
        sigma leaves that axis unfiltered. The input dictionary is unchanged.

    Raises
    ------
    ValueError
        If settings are unknown or invalid, an active physical axis lacks
        calibration, or Z filtering is requested with legacy isotropization.
    """
    unknown = args.keys() - {"method", "sigma", "sigma_units", "scope", "truncate", "mode", "cval"}
    if unknown:
        raise ValueError(f"Unknown gaussian arguments: {unknown!r}.")

    scope = args.get("scope")
    if scope not in ("plane", "volume"):
        raise ValueError("gaussian requires scope='plane' or scope='volume'.")
    axes = "YX" if scope == "plane" else "ZYX"
    units = args.get("sigma_units", "um")
    if units not in ("um", "px"):
        raise ValueError("gaussian sigma_units must be 'um' or 'px'.")

    sigma = args.get("sigma")
    if isinstance(sigma, Real) and not isinstance(sigma, bool):
        if not isfinite(sigma) or sigma <= 0:
            raise ValueError("gaussian scalar sigma must be finite and positive.")
        sigma = [sigma] * len(axes)
    if (not isinstance(sigma, (tuple, list, np.ndarray))
            or np.ndim(sigma) != 1 or len(sigma) != len(axes)):
        raise ValueError(f"gaussian sigma must be a scalar or a sequence in {axes} order.")

    truncate = args.get("truncate", 4.0)
    if not isinstance(truncate, Real) or isinstance(truncate, bool) or not isfinite(truncate) or truncate <= 0:
        raise ValueError("gaussian truncate must be finite and positive.")
    mode = args.get("mode", "reflect")
    if mode not in ("reflect", "nearest", "mirror", "wrap", "constant"):
        raise ValueError(f"Unsupported gaussian boundary mode {mode!r}.")
    cval = args.get("cval", 0.0)
    if "cval" in args and mode != "constant":
        raise ValueError("gaussian cval requires mode='constant'.")
    if not isinstance(cval, Real) or isinstance(cval, bool) or not isfinite(cval):
        raise ValueError("gaussian cval must be finite.")

    # Legacy isotropization resamples Z only. The lateral sampling is unchanged.
    sizes = spatial_shape[-len(axes):] if spatial_shape is not None else (None,) * len(axes)
    native_sigma = []
    for axis, value, spacing, size in zip(axes, sigma, voxel_size[-len(axes):], sizes):
        if not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value) or value < 0:
            raise ValueError("gaussian per-axis sigma values must be finite and nonnegative.")
        value = float(value)
        if size == 1 or value == 0:
            native_sigma.append(0.0)
            continue
        if axis == "Z" and make_isotropic:
            raise ValueError("Gaussian filtering along Z cannot be combined with make_isotropic.")
        if units == "um":
            if spacing is None:
                raise ValueError(f"gaussian sigma in um requires {axis} voxel_size_um for the filtered axis.")
            value /= spacing
        if not isfinite(value * truncate):
            raise ValueError("gaussian sigma and truncate must give a finite kernel extent.")
        native_sigma.append(value)
    return dict(method="gaussian", scope=scope, sigma=tuple(native_sigma),
                truncate=float(truncate), mode=mode, cval=float(cval))


def gaussian(image, scope, sigma, truncate, mode, cval, *, output_dtype=None):
    """Smooth selected fluorescence channels with a spatial Gaussian.

    Parameters
    ----------
    image : numpy.ndarray
        Selected model input in CYX plane or ZCYX observation order.
    scope : {"plane", "volume"}
        Plane scope filters YX independently for every Z slice. Volume scope
        takes a ZCYX observation and filters ZYX. Neither scope filters C.
    sigma : tuple of float
        Validated per-axis standard deviations in sample units, in YX or ZYX
        order according to the scope. Zero skips the corresponding axis.
    truncate : float
        Positive kernel extent in standard deviations.
    mode : {"reflect", "nearest", "mirror", "wrap", "constant"}
        SciPy boundary extension on filtered axes.
    cval : float
        Padding value in the input intensity units for constant mode.
    output_dtype : numpy.dtype or None, optional
        Floating working and output dtype. None uses the ordinary Gaussian
        filtering policy. Background subtraction can request higher precision.

    Returns
    -------
    numpy.ndarray
        Filtered array with the same shape. By default, boolean and up-to-16-bit
        integer inputs produce float32. Wider integers produce float64. Float16
        is promoted to float32, and float32 and float64 retain their precision.

    Raises
    ------
    TypeError
        If an input dtype outside the supported real image types is supplied.

    Notes
    -----
    The operation preserves the intensity scale and leaves the input intact.
    Float64 cannot represent every 64-bit integer exactly. SciPy stores
    intermediate passes in the floating output buffer. For float16 input
    the owned floating conversion is reused as that buffer.

    See Also
    --------
    scipy.ndimage.gaussian_filter : Separable Gaussian filtering and padding.
    """
    if scope == "plane":
        sigma = (0.0,) * (image.ndim - 2) + sigma
    else:
        sigma = (sigma[0], 0.0, *sigma[1:])

    # SciPy stores intermediate passes in the output dtype.
    dtype = image.dtype
    if dtype.kind in "bui":
        default = np.float32 if dtype.itemsize <= 2 else np.float64
        output = default if output_dtype is None else output_dtype
    elif dtype.kind == "f" and dtype.itemsize <= 8:
        if dtype.itemsize == 2:
            image = image.astype(np.float32 if output_dtype is None else output_dtype)
            output = image
        else:
            output = dtype if output_dtype is None else output_dtype
    else:
        raise TypeError(f"Unsupported image dtype for gaussian: {dtype}.")
    return gaussian_filter(image, sigma, output=output, truncate=truncate, mode=mode, cval=cval)
