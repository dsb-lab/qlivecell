from fractions import Fraction
from math import floor, isfinite, isqrt, lcm
from numbers import Real

import numpy as np
from scipy.ndimage import grey_closing, grey_opening


_NEIGHBOUR_ERROR = "The requested top-hat radius does not include neighbouring spatial samples."


def check_tophat_args(args, voxel_size, spatial_shape, make_isotropic):
    """Resolve spatial semi-axes and boundary settings for either top-hat.

    Parameters
    ----------
    args : dict
        Required `radius` and `scope`. Radius is a finite nonnegative
        scalar or a sequence of semi-axes in YX order for `"plane"` or
        ZYX for `"volume"`. `radius_units` defaults to `"um"`. Use
        `"px"` for native pixel or Z-plane steps, including fractions.
        `mode` is `"reflect"` (default), `"nearest"`, `"mirror"`, `"wrap"`
        or `"constant"`. Only constant mode accepts a finite `cval` in
        the current intensity units, default zero.
    voxel_size : tuple of float or None
        Calibrated voxel sizes in micrometres in ZYX order. A physical
        radius requires spacing on each relevant axis.
    spatial_shape : tuple of int or None
        Native ZYX shape, if known. Known singleton axes are inactive.
    make_isotropic : bool
        Whether legacy Z resampling precedes preprocessing.

    Returns
    -------
    dict
        New settings with exact decimal-derived semi-axes in native
        sample steps. The input dictionary is unchanged.

    Raises
    ------
    ValueError
        If settings are invalid, a relevant axis lacks calibration,
        Z filtering would use the legacy isotropized grid, or the
        footprint contains only its centre.
    """
    method = args["method"]
    unknown = args.keys() - {"method", "radius", "radius_units", "scope", "mode", "cval"}
    if unknown:
        raise ValueError(f"Unknown {method} arguments: {unknown!r}.")
    scope = args.get("scope")
    if scope not in ("plane", "volume"):
        raise ValueError(f"{method} requires scope='plane' or scope='volume'.")
    axes = "YX" if scope == "plane" else "ZYX"
    units = args.get("radius_units", "um")
    if units not in ("um", "px"):
        raise ValueError(f"{method} radius_units must be 'um' or 'px'.")

    radius = args.get("radius")
    if isinstance(radius, Real) and not isinstance(radius, bool):
        radius = (radius,) * len(axes)
    if (not isinstance(radius, (tuple, list, np.ndarray))
            or np.ndim(radius) != 1 or len(radius) != len(axes)):
        raise ValueError(f"{method} radius must be a scalar or a sequence in {axes} order.")

    mode = args.get("mode", "reflect")
    if mode not in ("reflect", "nearest", "mirror", "wrap", "constant"):
        raise ValueError(f"Unsupported {method} boundary mode {mode!r}.")
    cval = args.get("cval", 0)
    if "cval" in args and mode != "constant":
        raise ValueError(f"{method} cval requires mode='constant'.")
    if not isinstance(cval, Real) or isinstance(cval, bool) or not isfinite(cval):
        raise ValueError(f"{method} cval must be finite.")

    sizes = spatial_shape[-len(axes):] if spatial_shape is not None else (None,) * len(axes)
    native_radius = []
    for axis, value, spacing, size in zip(axes, radius, voxel_size[-len(axes):], sizes):
        if not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value) or value < 0:
            raise ValueError(f"{method} radii must be finite and nonnegative.")
        if size == 1 or value == 0:
            native_radius.append(Fraction(0))
            continue
        if axis == "Z" and make_isotropic and (units == "um" or value >= 1):
            raise ValueError(f"{method} along Z cannot be combined with make_isotropic.")
        radius_samples = Fraction(str(value))
        if units == "um":
            if spacing is None:
                raise ValueError(f"{method} radius in um requires {axis} voxel_size_um for the filtered axis.")
            radius_samples /= Fraction(str(spacing))
        native_radius.append(radius_samples)
    if max(native_radius) < 1:
        raise ValueError(_NEIGHBOUR_ERROR)
    return dict(method=method, scope=scope, radius=tuple(native_radius), mode=mode, cval=cval)


def _white_tophat_footprint(radius, shape):
    """Sample a centred flat ellipse or ellipsoid on the input grid.

    Parameters
    ----------
    radius : tuple of Fraction
        Spatial semi-axes in native steps, in the order of `shape`.
    shape : tuple of int
        YX or ZYX image dimensions. Singleton axes contribute only the
        centre. Larger active axes use the full requested footprint.

    Returns
    -------
    numpy.ndarray
        Symmetric Boolean support with odd dimensions. On active axes
        an offset is included if the sum of its squared fractions of
        the semi-axes is at most one.

    Raises
    ------
    ValueError
        If the footprint would contain only its centre.

    Notes
    -----
    Integer arithmetic keeps samples on the mathematical boundary and
    excludes samples just outside. Only the Boolean footprint is
    allocated. The SciPy backend performs the opening.
    """
    extent = tuple(floor(r) if size > 1 else 0 for r, size in zip(radius, shape))
    if max(extent) < 1:
        raise ValueError(_NEIGHBOUR_ERROR)

    # In each row, solve the ellipsoid inequality for the last offset.
    weights = tuple(1 / r**2 if e else Fraction(0) for r, e in zip(radius, extent))
    total = lcm(*(w.denominator for w in weights))
    weights = tuple(int(w * total) for w in weights)
    footprint = np.zeros(tuple(2 * e + 1 for e in extent), dtype=bool)
    centre = extent[-1]
    for row in np.ndindex(footprint.shape[:-1]):
        remaining = total
        for index, e, weight in zip(row, extent[:-1], weights[:-1]):
            remaining -= (index - e)**2 * weight
        if remaining >= 0:
            reach = isqrt(remaining // weights[-1]) if centre else 0
            footprint[row + (slice(centre - reach, centre + reach + 1),)] = True
    return footprint


def _tophat_residual(image, footprint, mode, cval, output, black):
    """Write a SciPy opening or closing residual for one spatial image.

    Parameters
    ----------
    image : numpy.ndarray
        A YX or ZYX image validated for this operation. Float16 has
        already been promoted to float32 for this channel.
    footprint : numpy.ndarray
        Centred Boolean support matching the spatial dimensions.
    mode : str
        Validated SciPy boundary extension.
    cval : float
        Validated constant padding intensity.
    output : numpy.ndarray
        Destination of matching shape and a dtype that can represent
        the residual safely.
    black : bool
        Use closing minus image when true, image minus opening otherwise.

    Raises
    ------
    FloatingPointError
        If the floating residual overflows its output dtype.

    Notes
    -----
    SciPy allocates an intermediate. For oversized windows
    with periodic or reflected boundaries, explicitly extend affected
    axes to avoid SciPy's large-offset indexing errors. The margin
    covers both passes. The input is unchanged.
    """
    extent = tuple(size // 2 for size in footprint.shape)
    morphology = grey_closing if black else grey_opening
    pad_mode = {"wrap": "wrap", "reflect": "symmetric", "mirror": "reflect"}.get(mode)
    if pad_mode is not None and any(r >= n for r, n in zip(extent, image.shape)):
        margin = tuple(2 * r if r >= n else 0 for r, n in zip(extent, image.shape))
        extended = np.pad(image, tuple((m, m) for m in margin), mode=pad_mode)
        filtered = morphology(extended, footprint=footprint, mode=mode)
        interior = tuple(slice(m, m + n) for m, n in zip(margin, image.shape))
        output[...] = filtered[interior]
    else:
        morphology(image, footprint=footprint, mode=mode, cval=cval, output=output)
    first, second = (output, image) if black else (image, output)
    with np.errstate(over="raise", invalid="raise"):
        np.subtract(first, second, dtype=output.dtype, out=output)


def white_tophat(image, scope, radius, mode, cval, kernels):
    """Subtract a flat grayscale opening from selected fluorescence channels.

    An erosion takes the neighbourhood minimum, and the following dilation
    takes the maximum of the eroded image. Subtracting the opening retains
    bright features that do not admit the footprint. Broad foreground can
    be absorbed into the background estimate.

    Parameters
    ----------
    image : numpy.ndarray
        Selected CYX plane or ZCYX observation. Accepts finite real images
        with boolean, integer through 64 bits or float16/32/64 dtype.
    scope : {"plane", "volume"}
        Open each channel's YX planes separately, or open each channel's
        ZYX volume. Neither mode filters across C or time.
    radius : tuple of Fraction
        Validated ellipse or ellipsoid semi-axes in native sample steps.
    mode : {"reflect", "nearest", "mirror", "wrap", "constant"}
        Boundary extension for both erosion and dilation.
    cval : float
        Constant padding intensity. Its integral value must fit integer
        or boolean input and be exactly representable. For floating input
        it must fit the input's finite range and is rounded to that dtype.
    kernels : dict
        Footprint workspace reused across channels and planes of an
        observation.

    Returns
    -------
    numpy.ndarray
        Independent residual in the input intensity units and shape.
        Float16 uses float32; float32 and float64 retain their dtype.
        Unsigned input keeps its dtype except in constant mode.
        Boolean becomes uint8 outside constant mode. Signed input and
        integer or boolean constant mode use the next wider signed
        integer, up to int64. Constant padding can yield negative edge
        residuals. No clipping or normalization is performed.

    Raises
    ------
    TypeError
        If the intensity dtype is unsupported.
    ValueError
        If spatial support is centre-only, a volume operation receives
        a plane, intensities are nonfinite or outside the contiguous
        exact float64 integer range, or constant padding is invalid.
    FloatingPointError
        If the residual overflows its floating output dtype.

    Notes
    -----
    The input is unchanged. The result holds one plane for streamed
    plane-only processing, or a full observation when requested.
    SciPy needs an erosion intermediate per channel and large
    footprints can require substantial native scratch space.

    See Also
    --------
    scipy.ndimage.grey_opening : Flat grayscale erosion then dilation.
    """
    return _tophat(image, scope, radius, mode, cval, kernels, black=False)


def black_tophat(image, scope, radius, mode, cval, kernels):
    """Enhance dark structures using a flat grayscale closing residual.

    Parameters
    ----------
    image : numpy.ndarray
        Finite CYX plane or ZCYX volume with a Boolean, integer or
        floating dtype through 64 bits.
    scope : {"plane", "volume"}
        Close YX planes separately or work on one ZYX observation.
        Channels and time points remain independent.
    radius : tuple of Fraction
        Calibrated YX or ZYX elliptical semi-axes in native samples.
    mode : {"reflect", "nearest", "mirror", "wrap", "constant"}
        Boundary extension for dilation and erosion.
    cval : float
        Constant padding intensity. Uses the same valid range and
        rounding rules as `white_tophat`.
    kernels : dict
        Per-observation workspace for reusing sampled footprints.

    Returns
    -------
    numpy.ndarray
        Independent same-shape array in native units containing closing
        minus image. Uses the dtype promotion rules of `white_tophat`.
        Constant padding may produce signed edge residuals.

    Raises
    ------
    TypeError
        If the input dtype is unsupported.
    ValueError
        If the footprint, layout, intensities or padding are invalid.
    FloatingPointError
        If floating subtraction overflows.

    Notes
    -----
    Dilation followed by erosion fills dark depressions smaller than the
    footprint. Polarity reverses in the residual, making those structures
    bright. The input is unchanged. The spatial filter needs a temporary
    array, and very large footprints can require additional padding.

    See Also
    --------
    scipy.ndimage.grey_closing : Flat grayscale dilation then erosion.

    Examples
    --------
    Use `{"method": "black_tophat", "scope": "plane", "radius": 8,
    "radius_units": "px"}` to highlight dark structures below that
    footprint size.
    """
    return _tophat(image, scope, radius, mode, cval, kernels, black=True)


def _tophat(image, scope, radius, mode, cval, kernels, black):
    """Run the spatial morphology residual with shared dtype and padding rules.

    Parameters
    ----------
    image, scope, radius, mode, cval, kernels
        See `white_tophat`. The input is unchanged and the output
        buffer is reused for the residual.
    black : bool
        Select closing minus input instead of input minus opening.

    Returns
    -------
    numpy.ndarray
        Independent same-shape residual in the input intensity units.
    """
    method = "black_tophat" if black else "white_tophat"
    shape = image.shape[-2:]
    if scope == "volume":
        if image.ndim != 4:
            raise ValueError(f"Volume {method} requires a ZCYX observation.")
        shape = (image.shape[0], *shape)
    key = ("tophat", radius, shape)
    if key not in kernels:
        kernels[key] = _white_tophat_footprint(radius, shape)
    footprint = kernels[key]

    dtype = image.dtype
    if dtype.kind not in "biuf" or dtype.itemsize > 8:
        raise TypeError(f"Unsupported image dtype for {method}: {dtype}.")
    output_dtype = dtype
    if dtype.kind == "f":
        if not (isfinite(image.min()) and isfinite(image.max())):
            raise ValueError(f"{method} requires finite image intensities.")
        if mode == "constant":
            if abs(cval) > float(np.finfo(dtype).max):
                raise ValueError(f"{method} cval must be within the finite range of the input dtype.")
            cval = dtype.type(cval)
        if dtype.itemsize == 2:
            output_dtype = np.dtype(np.float32)
    else:
        limit = 2**53
        if dtype.itemsize == 8 and (int(image.min()) < -limit or int(image.max()) > limit):
            raise ValueError(f"{method} requires 64-bit integers within [-2**53, 2**53].")
        if mode == "constant":
            lower, upper = (0, 1) if dtype.kind == "b" else (np.iinfo(dtype).min, np.iinfo(dtype).max)
            if int(cval) != cval or not lower <= int(cval) <= upper or abs(int(cval)) > limit:
                raise ValueError(f"{method} cval must be an integer representable in the input dtype and float64's exact range.")
        if dtype.kind == "i" or mode == "constant":
            output_dtype = np.dtype(f"i{min(2 * dtype.itemsize, 8)}")
        elif dtype.kind == "b":
            output_dtype = np.dtype(np.uint8)

    corrected = np.empty(image.shape, dtype=output_dtype)
    if scope == "volume":
        for channel in range(image.shape[1]):
            signal = image[:, channel]
            if dtype == np.dtype(np.float16):
                signal = signal.astype(output_dtype)
            _tophat_residual(signal, footprint, mode, cval, corrected[:, channel], black)
    else:
        planes = image[None] if image.ndim == 3 else image
        targets = corrected[None] if image.ndim == 3 else corrected
        for plane, target in zip(planes, targets):
            for channel, signal in enumerate(plane):
                if dtype == np.dtype(np.float16):
                    signal = signal.astype(output_dtype)
                _tophat_residual(signal, footprint, mode, cval, target[channel], black)
    return corrected
