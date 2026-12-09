from fractions import Fraction
from math import floor, isfinite
from numbers import Real

import numpy as np
from skimage.restoration import ball_kernel, ellipsoid_kernel
from skimage.restoration import rolling_ball as estimate_background


_NEIGHBOUR_ERROR = "The requested rolling_ball radius does not include neighbouring spatial samples."


def check_rolling_ball_args(args, voxel_size, spatial_shape, make_isotropic):
    """Resolve rolling ball settings and calibrate the spatial semi-axes.

    Parameters
    ----------
    args : dict
        Rolling ball settings. Required keys are `radius`, `kernel_height`
        and `scope`. Radius is a finite nonnegative scalar or one value per
        spatial axis, in YX order for ``"plane"`` and ZYX for ``"volume"``.
        `radius_units` is ``"um"`` by default or ``"px"`` for native sample
        steps. `kernel_height` is positive and finite, measured in the
        numerical intensity units at this pipeline step.
    voxel_size : tuple of float or None
        Resolved spacings in micrometres in ZYX order. A nonzero physical
        radius on a nonsingleton axis requires calibration.
    spatial_shape : tuple of int or None
        Native ZYX shape when known. Singleton axes are inactive.
    make_isotropic : bool
        Whether Z has been resampled by the legacy transformation.

    Returns
    -------
    dict
        New settings with exact fractional semi-axes to float64 precision
        in native sample steps. The input settings are unchanged.

    Raises
    ------
    ValueError
        If settings are invalid, a contributing axis lacks calibration,
        Z processing would use an active axis on the resampled grid, or
        the resolved radii do not include a neighbouring spatial sample.
    """
    unknown = args.keys() - {"method", "scope", "radius", "radius_units", "kernel_height"}
    if unknown:
        raise ValueError(f"Unknown rolling_ball arguments: {unknown!r}.")
    scope = args.get("scope")
    if scope not in ("plane", "volume"):
        raise ValueError("rolling_ball requires scope='plane' or scope='volume'.")
    axes = "YX" if scope == "plane" else "ZYX"
    units = args.get("radius_units", "um")
    if units not in ("um", "px"):
        raise ValueError("rolling_ball radius_units must be 'um' or 'px'.")

    height = args.get("kernel_height")
    if not isinstance(height, Real) or isinstance(height, bool) or not isfinite(height) or height <= 0:
        raise ValueError("rolling_ball kernel_height must be finite and positive.")
    radius = args.get("radius")
    if isinstance(radius, Real) and not isinstance(radius, bool):
        radius = (radius,) * len(axes)
    if (not isinstance(radius, (tuple, list, np.ndarray))
            or np.ndim(radius) != 1 or len(radius) != len(axes)):
        raise ValueError(f"rolling_ball radius must be a scalar or a sequence in {axes} order.")

    sizes = spatial_shape[-len(axes):] if spatial_shape is not None else (None,) * len(axes)
    native_radius = []
    for axis, value, spacing, size in zip(axes, radius, voxel_size[-len(axes):], sizes):
        if not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value) or value < 0:
            raise ValueError("rolling_ball radii must be finite and nonnegative.")
        if size == 1 or value == 0:
            native_radius.append(0.0)
            continue
        if axis == "Z" and make_isotropic and (units == "um" or value >= 1):
            raise ValueError("Rolling ball along Z cannot be combined with make_isotropic.")
        if units == "um":
            if spacing is None:
                raise ValueError(f"rolling_ball radius in um requires {axis} voxel_size_um for the filtered axis.")
            try:
                value = float(Fraction(str(value)) / Fraction(str(spacing)))
            except OverflowError as exc:
                raise ValueError("rolling_ball radius in native steps must be finite.") from exc
        native_radius.append(float(value))
    # Singleton radii are zero. The first axial neighbour is one sample away.
    if max(native_radius) < 1:
        raise ValueError(_NEIGHBOUR_ERROR)
    return dict(method="rolling_ball", scope=scope, radius=tuple(native_radius), kernel_height=float(height))


def _rolling_ball_kernel(native_radii, kernel_height, spatial_shape):
    """Build the sampled upper cap for a calibrated rolling ball.

    Parameters
    ----------
    native_radii : tuple of float
        Spatial semi-axes in native steps, in the order of `spatial_shape`.
    kernel_height : float
        Apex height in the current intensity units.
    spatial_shape : tuple of int
        YX or ZYX image dimensions. Offsets that cannot reach the image
        are omitted. Zero and subpixel axes contribute only the center.

    Returns
    -------
    numpy.ndarray
        Float64 top cap with infinity outside its support. Integer,
        uncropped axes use scikit-image kernels. Fractional or cropped
        axes evaluate the same ellipsoid at native sample offsets.

    Raises
    ------
    ValueError
        If the effective support contains only the central sample. Its
        background estimate would equal the input at every pixel.
    """
    extent = tuple(min(floor(r), size - 1) for r, size in zip(native_radii, spatial_shape))
    if max(extent) < 1:
        raise ValueError(_NEIGHBOUR_ERROR)
    ndim = len(spatial_shape)
    if all(r == kernel_height and r == e for r, e in zip(native_radii, extent)):
        return ball_kernel(kernel_height, ndim)
    if all(r == e and e for r, e in zip(native_radii, extent)):
        return ellipsoid_kernel(tuple(2 * e for e in extent), kernel_height)

    # Evaluate only the cap geometry here. Scikit-image performs the rolling.
    cap = np.zeros(tuple(2 * e + 1 for e in extent), dtype=np.float64)
    for axis, (r, e) in enumerate(zip(native_radii, extent)):
        if e:
            index = (None,) * axis + (slice(None),) + (None,) * (ndim - axis - 1)
            cap += ((np.arange(-e, e + 1) / r) ** 2)[index]
    outside = cap > 1
    np.subtract(1, cap, out=cap)
    np.maximum(cap, 0, out=cap)
    np.sqrt(cap, out=cap)
    np.multiply(cap, kernel_height, out=cap)
    cap[outside] = np.inf
    return cap


def _subtract_background(image, kernel, output):
    """Subtract a prepared rolling ball background from one spatial image.

    Parameters
    ----------
    image : ndarray
        A real YX or ZYX array. Integer amplitudes above 2**53 and nonfinite
        samples are unsupported.
    kernel : ndarray
        A cap from _rolling_ball_kernel matching the spatial dimensionality.
    output : ndarray
        Float64 destination with the image shape. Stores the residual in
        the input intensity units.

    Raises
    ------
    TypeError
        If the dtype is unsupported.
    ValueError
        If the input contains NaN or infinity or is outside the exact
        float64 integer range.
    FloatingPointError
        If the corrected intensity overflows Float64.

    Notes
    -----
    Scikit-image estimates the background with positive-infinity padding,
    so only in-bounds neighbors constrain the cap. A Float64 working input
    preserves fractional background estimates. Subtraction writes straight
    to the output. Scikit-image allocates a padded spatial image and kernel
    buffers. Ordinary floating-point rounding still applies.
    """
    if image.dtype.kind not in "biuf" or image.dtype.itemsize > 8:
        raise TypeError(f"Unsupported image dtype for rolling_ball: {image.dtype}.")
    if image.dtype.kind in "iu" and image.dtype.itemsize == 8:
        if int(image.min()) < -(2**53) or int(image.max()) > 2**53:
            raise ValueError("Rolling ball cannot represent integer intensities outside ±2**53 exactly.")
    signal = image.astype(np.float64, copy=False)
    if not np.isfinite(signal).all():
        raise ValueError("Rolling ball requires finite image intensities.")
    background = estimate_background(signal, kernel=kernel)
    with np.errstate(over="raise", invalid="raise"):
        np.subtract(signal, background, out=output)


def rolling_ball(image, scope, radius, kernel_height, kernels):
    """Subtract the background from each selected fluorescence channel.

    Parameters
    ----------
    image : numpy.ndarray
        Selected CYX plane or ZCYX observation.
    scope : {"plane", "volume"}
        Estimate spatially on separate YX planes or ZYX volumes. Volume
        scope requires an observation. Neither scope filters C or time.
    radius : tuple of float
        Validated spatial semi-axes in native sample steps.
    kernel_height : float
        Validated apex height in the current numerical intensity units.
    kernels : dict
        Kernel arrays reused within one observation's preprocessing.

    Returns
    -------
    numpy.ndarray
        Independent float64 array of the input shape and intensity units.

    Raises
    ------
    TypeError
        If the input dtype is unsupported.
    ValueError
        If volume scope receives a plane, the effective kernel has no
        neighbouring sample, or intensities are nonfinite or integers
        outside the contiguous exact float64 integer range.
    FloatingPointError
        If subtraction overflows float64.

    Notes
    -----
    Intended for bright structures on a darker background. The cap can
    follow broad foreground structures and is sensitive to dark outliers.
    Scale its height with the slope of an affine intensity transform.
    The input is preserved. No clipping or normalization is applied.
    The library allocates padding and background for one spatial image at
    a time. Large volume kernels can be computationally expensive.
    """
    shape = image.shape[-2:]
    if scope == "volume":
        if image.ndim != 4:
            raise ValueError("Volume rolling_ball requires a ZCYX observation.")
        shape = (image.shape[0], *shape)
    key = (radius, kernel_height, shape)
    if key not in kernels:
        kernels[key] = _rolling_ball_kernel(radius, kernel_height, shape)
    kernel = kernels[key]
    corrected = np.empty(image.shape, dtype=np.float64)
    if scope == "volume":
        for channel in range(image.shape[1]):
            _subtract_background(image[:, channel], kernel, corrected[:, channel])
    else:
        planes = image[None] if image.ndim == 3 else image
        targets = corrected[None] if image.ndim == 3 else corrected
        for plane, target in zip(planes, targets):
            for channel, signal in enumerate(plane):
                _subtract_background(signal, kernel, target[channel])
    return corrected
