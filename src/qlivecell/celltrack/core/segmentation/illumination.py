from numbers import Real

import numpy as np


def check_illumination_args(args, spatial_shape, make_isotropic):
    """Validate an explicit multiplicative illumination field.

    Parameters
    ----------
    args : dict
        Unresolved settings using `multiplicative_illumination` parameters.
    spatial_shape : tuple of int or None
        Known native ZYX shape. The channel count is checked against
        the prepared image when the operation runs.
    make_isotropic : bool
        Whether legacy Z resampling precedes preprocessing.

    Returns
    -------
    dict
        Independent settings with a float64 copy of the dimensionless gain.

    Raises
    ------
    ValueError
        If the calibration values or spatial layout are invalid.
    """
    unknown = args.keys() - {"method", "scope", "gain", "min_gain"}
    if unknown:
        raise ValueError(f"Unknown multiplicative_illumination arguments: {unknown!r}.")
    scope = args.get("scope")
    gain = _check_calibration_array(args.get("gain"), scope, spatial_shape, make_isotropic)
    min_gain = args.get("min_gain")
    if (not isinstance(min_gain, Real) or isinstance(min_gain, bool)
            or not np.isfinite(min_gain) or min_gain <= 0):
        raise ValueError("multiplicative_illumination min_gain must be finite and positive.")
    if gain.min() < min_gain:
        raise ValueError("multiplicative_illumination gain values must be at least min_gain.")
    return dict(method="multiplicative_illumination", scope=scope, gain=gain)


def multiplicative_illumination(image, scope, gain):
    """Correct a measured spatial gain without estimating a field from cells.

    Parameters
    ----------
    image : numpy.ndarray
        Finite CYX plane or ZCYX observation in the same sampling
        grid and prepared channel order as the gain field.
    scope : {"plane", "volume"}
        Reuse a CYX gain for each Z plane, or use one ZCYX gain.
        There is no estimation across channels or time.
    gain : numpy.ndarray
        Required dimensionless gain field as observed / true signal.
        Every gain must meet the configured positive `min_gain`.
        An additive offset must be corrected separately.

    Returns
    -------
    numpy.ndarray
        Independent same-shape float64 image containing image / gain
        in the current intensity units. Signed values are retained.

    Raises
    ------
    TypeError
        If the intensity dtype is unsupported.
    ValueError
        If values are invalid or the calibration does not match the image.
    FloatingPointError
        If the corrected intensity overflows.

    Notes
    -----
    A gain of one preserves intensities. Low gain amplifies noise,
    which motivates an explicitly chosen calibration floor. The field
    is supplied by the researcher and must be comparable to the
    acquisition, optical setup, and exposure. The input and gains are
    unchanged. One buffer holds the corrected image.

    Examples
    --------
    For a registered single-channel gain image `gain_yx`, use
    `{"method": "multiplicative_illumination", "scope": "plane",
    "gain": gain_yx[None], "min_gain": 0.2}`.
    """
    return _divide_gain(image, scope, gain)


def check_flat_field_args(args, spatial_shape, make_isotropic):
    """Derive a relative gain from registered uniform and dark exposures.

    Parameters
    ----------
    args : dict
        Unresolved flat-field configuration. Includes `flat`, `dark`
        and a finite positive `min_signal` in current count units.
    spatial_shape : tuple of int or None
        Known native ZYX shape.
    make_isotropic : bool
        Whether legacy Z resampling precedes preprocessing.

    Returns
    -------
    dict
        Independent settings with the dark image and a gain field
        normalized per channel by the mean dark-subtracted flat.

    Raises
    ------
    ValueError
        If the calibration values or layouts are invalid.
    FloatingPointError
        If the gain calculation is not representable.
    """
    unknown = args.keys() - {"method", "scope", "flat", "dark", "min_signal"}
    if unknown:
        raise ValueError(f"Unknown flat_field_correction arguments: {unknown!r}.")
    scope = args.get("scope")
    flat = _check_calibration_array(args.get("flat"), scope, spatial_shape, make_isotropic)
    dark = _check_calibration_array(args.get("dark"), scope, spatial_shape, make_isotropic)
    if flat.shape != dark.shape:
        raise ValueError("Flat and dark calibration arrays must have the same shape.")
    min_signal = args.get("min_signal")
    if (not isinstance(min_signal, Real) or isinstance(min_signal, bool)
            or not np.isfinite(min_signal) or min_signal <= 0):
        raise ValueError("flat_field_correction min_signal must be finite and positive.")
    axes = (-2, -1) if scope == "plane" else (0, 2, 3)
    with np.errstate(over="raise", invalid="raise", under="raise"):
        flat -= dark
        if flat.min() < min_signal:
            raise ValueError("Flat minus dark must reach min_signal at every calibration sample.")
        flat /= flat.mean(axis=axes, keepdims=True)
    return dict(method="flat_field_correction", scope=scope, gain=flat, dark=dark)


def flat_field_correction(image, scope, gain, dark):
    """Subtract measured dark signal and correct relative sensitivity.

    Parameters
    ----------
    image : numpy.ndarray
        CYX plane or ZCYX observation of finite intensities through
        64 bits. Integer counts must lie in [-2**53, 2**53].
    scope : {"plane", "volume"}
        Reuse CYX calibration across Z or require registered ZCYX
        calibration. Each channel has its own normalization reference.
    gain : numpy.ndarray
        Validated positive relative gain, from the dark-subtracted
        uniform flat divided by its channel-wise spatial mean.
    dark : numpy.ndarray
        Dark counts on the same sampling grid as the gain.

    Returns
    -------
    numpy.ndarray
        Independent float64 image containing (image - dark) / gain
        in dark-corrected input units. No clipping is applied.

    Raises
    ------
    ValueError
        If intensities are invalid or the calibration does not fit.
    TypeError
        If the image dtype is unsupported.
    FloatingPointError
        If subtraction or division overflows.

    Notes
    -----
    The uniform flat and dark exposures must be calibrated for the
    sample settings and aligned pixel by pixel. The correction does
    not estimate gain from specimen intensities, repair saturation or
    restore lost photons. It uses a single output buffer and leaves
    the image and calibration intact.

    Examples
    --------
    Use `{"method": "flat_field_correction", "scope": "plane",
    "flat": flat_yx[None], "dark": dark_yx[None], "min_signal": 20}`
    with registered calibration exposures.
    """
    return _divide_gain(image, scope, gain, dark)


def check_depth_attenuation_args(args, spatial_shape, make_isotropic):
    """Validate a measured per-plane, per-channel transmission profile.

    Parameters
    ----------
    args : dict
        Unresolved volume settings including a ZC array `transmission`
        and finite `min_transmission` in (0, 1].
    spatial_shape : tuple of int or None
        Native ZYX shape, if known.
    make_isotropic : bool
        Whether legacy Z resampling precedes preprocessing.

    Returns
    -------
    dict
        Independent settings with a float64 transmission profile.
    """
    unknown = args.keys() - {"method", "scope", "transmission", "min_transmission"}
    if unknown:
        raise ValueError(f"Unknown depth_attenuation arguments: {unknown!r}.")
    if args.get("scope") != "volume" or make_isotropic:
        raise ValueError("depth_attenuation requires volume scope on the native Z sampling grid.")
    transmission = args.get("transmission")
    if not isinstance(transmission, np.ndarray) or transmission.ndim != 2:
        raise ValueError("depth_attenuation requires a ZC transmission array.")
    _check_counts(transmission)
    if spatial_shape is not None and transmission.shape[0] != spatial_shape[0]:
        raise ValueError("depth_attenuation transmission must contain one entry per native Z plane.")
    minimum = args.get("min_transmission")
    if not isinstance(minimum, Real) or isinstance(minimum, bool) or not 0 < minimum <= 1:
        raise ValueError("depth_attenuation min_transmission must be in (0, 1].")
    if transmission.min() < minimum or transmission.max() > 1:
        raise ValueError("depth_attenuation transmission must be between min_transmission and 1.")
    return dict(method="depth_attenuation", scope="volume", transmission=transmission.astype(np.float64))


def depth_attenuation(image, transmission):
    """Correct axial signal loss using a measured transmission profile.

    Parameters
    ----------
    image : numpy.ndarray
        Finite ZCYX volume sampled at the depths represented in the
        transmission array, after any dark offset correction.
    transmission : numpy.ndarray
        ZC array of dimensionless fractions in (0, 1]. Each entry is
        observed signal divided by unattenuated signal. The profile
        follows native Z and prepared segmentation channel order.

    Returns
    -------
    numpy.ndarray
        Same-shaped independent float64 image. Divides each YX plane
        by its measured transmission, retaining the current units.

    Raises
    ------
    ValueError
        If the layout does not match the profile or intensities are invalid.
    TypeError
        If the image dtype is unsupported.
    FloatingPointError
        If correction overflows.

    Notes
    -----
    The operation applies external calibration without fitting tissue
    intensity across Z. It assumes lateral uniformity of attenuation.
    The input is unchanged and one output buffer is used. It cannot
    undo detector saturation or the reduction in photon SNR with depth.

    Examples
    --------
    Supply `{"method": "depth_attenuation", "scope": "volume",
    "transmission": transmission_zc, "min_transmission": 0.2}` with
    a profile aligned to native Z planes.
    """
    if image.ndim != 4 or image.shape[:2] != transmission.shape:
        raise ValueError("depth_attenuation transmission must match the input ZC dimensions.")
    _check_counts(image)
    with np.errstate(over="raise", invalid="raise"):
        return np.divide(image, transmission[:, :, None, None], dtype=np.float64)


def _check_calibration_array(values, scope, spatial_shape, make_isotropic):
    """Validate a calibration image and capture a float64 copy.

    Parameters
    ----------
    values : numpy.ndarray
        Finite, nonempty CYX for plane scope or ZCYX for volume
        scope, using the native segmentation sampling grid.
    scope : {"plane", "volume"}
        Determine required calibration axes.
    spatial_shape : tuple of int or None
        Native ZYX shape, if known.
    make_isotropic : bool
        Volume calibration is incompatible with legacy Z resampling.

    Returns
    -------
    numpy.ndarray
        A validated independent float64 calibration image.
    """
    if scope not in ("plane", "volume"):
        raise ValueError("Illumination correction requires scope='plane' or scope='volume'.")
    if scope == "volume" and make_isotropic:
        raise ValueError("Volume calibration cannot be combined with make_isotropic.")
    ndim = 3 if scope == "plane" else 4
    if not isinstance(values, np.ndarray) or values.ndim != ndim:
        raise ValueError("Calibration must be a CYX plane or ZCYX volume matching scope.")
    _check_counts(values)
    shape = values.shape[-2:] if scope == "plane" else (values.shape[0], *values.shape[-2:])
    if spatial_shape is not None and shape != spatial_shape[-len(shape):]:
        raise ValueError("Calibration spatial shape must fit the native observation exactly.")
    return values.astype(np.float64)


def _check_counts(image):
    """Validate a numeric intensity array before exact float64 conversion.

    Parameters
    ----------
    image : numpy.ndarray
        Nonempty finite counts in a Boolean, integer or floating
        dtype up to 64 bits. Integers must lie in [-2**53, 2**53].

    Raises
    ------
    TypeError
        If the dtype is unsupported.
    ValueError
        If values are empty, nonfinite or would lose integer precision.
    """
    if image.dtype.kind not in "buif" or image.dtype.itemsize > 8:
        raise TypeError("Preprocessing requires Boolean, integer or float inputs through 64 bits.")
    if image.size == 0:
        raise ValueError("Preprocessing requires nonempty intensities.")
    minimum, maximum = image.min(), image.max()
    if not np.isfinite(minimum) or not np.isfinite(maximum):
        raise ValueError("Preprocessing requires finite intensities.")
    if image.dtype.kind in "ui" and (int(minimum) < -2**53 or int(maximum) > 2**53):
        raise ValueError("Preprocessing integer counts must be in [-2**53, 2**53].")


def _divide_gain(image, scope, gain, dark=None):
    """Apply a spatially aligned gain without implicit channel broadcasting.

    Parameters
    ----------
    image : numpy.ndarray
        CYX plane or ZCYX observation of native sampling, left intact.
    scope : {"plane", "volume"}
        Reuse a CYX gain across Z or require a full ZCYX field.
    gain : numpy.ndarray
        Positive prevalidated gain in the specified layout.
    dark : numpy.ndarray or None, optional
        Dark signal on the same grid, subtracted first if supplied.

    Returns
    -------
    numpy.ndarray
        Independent float64 image in the input intensity units.
    """
    _check_counts(image)
    if scope == "plane":
        shape = image.shape[-3:]
    else:
        shape = image.shape
    if shape != gain.shape:
        raise ValueError("Calibration shape and prepared input channel order must match the image.")
    with np.errstate(over="raise", invalid="raise"):
        if dark is None:
            return np.divide(image, gain, dtype=np.float64)
        output = np.subtract(image, dark, dtype=np.float64)
        np.divide(output, gain, out=output)
    return output
