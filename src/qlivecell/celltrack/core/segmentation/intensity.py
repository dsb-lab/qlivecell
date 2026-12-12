from numbers import Real

import numpy as np
from scipy.special import expit
from skimage.util import img_as_float32

from .illumination import _check_counts


def check_gamma_args(args):
    """Resolve the plane scope and finite positive gamma exponent.

    Parameters
    ----------
    args : dict
        Unresolved settings using the parameters of `gamma_correction`.

    Returns
    -------
    dict
        Independent settings with the exponent converted to float.

    Raises
    ------
    ValueError
        If the configuration is invalid.
    """
    unknown = args.keys() - {"method", "scope", "gamma"}
    if unknown:
        raise ValueError(f"Unknown gamma_correction arguments: {unknown!r}.")
    if args.get("scope") != "plane":
        raise ValueError("gamma_correction requires scope='plane'.")
    gamma = args.get("gamma", 1.0)
    if not isinstance(gamma, Real) or isinstance(gamma, bool) or not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma_correction gamma must be finite and positive.")
    return dict(method="gamma_correction", scope="plane", gamma=float(gamma))


def gamma_correction(image, gamma):
    """Redistribute unit-range intensities with a positive power law.

    Parameters
    ----------
    image : numpy.ndarray
        YX, CYX or ZCYX image of finite float16, float32 or float64
        intensities in [0, 1]. Scale detector counts in a separate step.
    gamma : float
        Positive, finite exponent. The configuration defaults to one.
        Values below one expand the low end and values above one
        expand the high end of the range.

    Returns
    -------
    numpy.ndarray
        Same-shaped independent output `image ** gamma` in [0, 1].
        Float16 uses float32 output, other floating dtypes are retained.

    Raises
    ------
    ValueError
        If the intensities are empty, nonfinite or outside [0, 1].
    TypeError
        If the dtype is unsupported.

    Notes
    -----
    Each pixel is transformed independently. No neighboring pixels,
    channels, planes or times enter the calculation. The operation
    allocates one output and leaves the input intact. Dark-end
    expansion strengthens low-intensity signal and noise. High powers
    can compress dim details to zero at finite precision.

    See Also
    --------
    numpy.power : Elementwise power used for the intensity map.

    Examples
    --------
    After scaling intensities to [0, 1], use
    `{"method": "gamma_correction", "scope": "plane", "gamma": 0.7}`.
    """
    _check_unit_intensities(image, "gamma_correction")
    output = np.empty(image.shape, dtype=np.result_type(np.float32, image.dtype))
    np.power(image, gamma, dtype=np.float64, out=output)
    return output


def check_sigmoid_args(args):
    """Resolve the plane scope, midpoint and gain for sigmoid correction.

    Parameters
    ----------
    args : dict
        Unresolved settings using the parameters of `sigmoid_correction`.

    Returns
    -------
    dict
        Independent settings with the midpoint and gain converted to float.

    Raises
    ------
    ValueError
        If the configuration is invalid.
    """
    unknown = args.keys() - {"method", "scope", "cutoff", "gain"}
    if unknown:
        raise ValueError(f"Unknown sigmoid_correction arguments: {unknown!r}.")
    if args.get("scope") != "plane":
        raise ValueError("sigmoid_correction requires scope='plane'.")
    cutoff = args.get("cutoff", 0.5)
    if not isinstance(cutoff, Real) or isinstance(cutoff, bool) or not 0 <= cutoff <= 1:
        raise ValueError("sigmoid_correction cutoff must be in [0, 1].")
    gain = args.get("gain", 10.0)
    if not isinstance(gain, Real) or isinstance(gain, bool) or not np.isfinite(gain) or gain <= 0:
        raise ValueError("sigmoid_correction gain must be finite and positive.")
    return dict(method="sigmoid_correction", scope="plane", cutoff=float(cutoff), gain=float(gain))


def sigmoid_correction(image, cutoff, gain):
    """Expand contrast around a chosen unit-range intensity.

    Parameters
    ----------
    image : numpy.ndarray
        YX, CYX or ZCYX image of finite float16, float32 or float64
        intensities in [0, 1]. Scale detector counts in a separate step.
    cutoff : float
        Midpoint of the logistic map, in [0, 1]. Defaults to 0.5 in the
        configuration.
    gain : float
        Finite positive slope factor. Defaults to 10 in the configuration.
        The curve has slope gain / 4 at the midpoint.

    Returns
    -------
    numpy.ndarray
        Same-shaped independent output `expit(gain * (image - cutoff))`
        in [0, 1]. Float16 uses float32 output, other floating dtypes
        are retained.

    Raises
    ------
    ValueError
        If the intensities are empty, nonfinite or outside [0, 1].
    TypeError
        If the dtype is unsupported.

    Notes
    -----
    Every pixel is transformed independently. The input is unchanged.
    A float64 workspace keeps the configured midpoint and slope precise.
    The operation can compress detail far from its midpoint and
    saturate numerically for large gains. Endpoints are not rescaled.

    See Also
    --------
    scipy.special.expit : Logistic sigmoid used for the intensity map.

    Examples
    --------
    After scaling intensities to [0, 1], use
    `{"method": "sigmoid_correction", "scope": "plane", "cutoff": 0.35}`.
    """
    _check_unit_intensities(image, "sigmoid_correction")
    output = np.subtract(image, cutoff, dtype=np.float64)
    output *= gain
    expit(output, out=output)
    return output.astype(np.result_type(np.float32, image.dtype), copy=False)


def _check_unit_intensities(image, method):
    """Require a nonempty floating image with finite values in [0, 1].

    Parameters
    ----------
    image : numpy.ndarray
        Input pixels to validate without copying or modifying them.
    method : str
        Operation name for the error message.

    Raises
    ------
    ValueError
        If the image is empty or contains values outside the domain.
    TypeError
        If the dtype is unsupported.
    """
    if image.dtype.type not in (np.float16, np.float32, np.float64):
        raise TypeError(f"{method} requires floating intensities in [0, 1].")
    if image.size == 0 or not (0 <= image.min() and image.max() <= 1):
        raise ValueError(f"{method} requires finite floating intensities in [0, 1].")


def check_inversion_args(args):
    """Resolve the explicit intensity bounds used for polarity inversion.

    Parameters
    ----------
    args : dict
        Unresolved settings using the parameters of `intensity_inversion`.

    Returns
    -------
    dict
        Independent settings with both bounds as float64 scalars.

    Raises
    ------
    ValueError
        If the configuration is invalid.
    """
    unknown = args.keys() - {"method", "scope", "low", "high"}
    if unknown:
        raise ValueError(f"Unknown intensity_inversion arguments: {unknown!r}.")
    if args.get("scope") != "plane":
        raise ValueError("intensity_inversion requires scope='plane'.")
    low, high = args.get("low"), args.get("high")
    if any(not isinstance(bound, Real) or isinstance(bound, bool) for bound in (low, high)):
        raise ValueError("intensity_inversion requires explicit real low and high bounds.")
    if any(isinstance(bound, (int, np.integer)) and abs(int(bound)) > 2**53 for bound in (low, high)):
        raise ValueError("intensity_inversion integer bounds must be in [-2**53, 2**53].")
    low, high = float(low), float(high)
    if not np.isfinite(low) or not np.isfinite(high) or not low < high:
        raise ValueError("intensity_inversion requires finite low < high.")
    return dict(method="intensity_inversion", scope="plane", low=low, high=high)


def intensity_inversion(image, low, high):
    """Reverse bright and dark contrast between explicit intensity bounds.

    Parameters
    ----------
    image : numpy.ndarray
        YX, CYX or ZCYX image of Boolean, integer or floating values
        up to 64 bits. All values must be finite and in [low, high].
        Integer counts must also be in [-2**53, 2**53] so that the
        conversion to float64 retains each observed value.
    low, high : float
        Required finite bounds, with low < high, in the image intensity
        units. For unit-range images supply 0 and 1 explicitly.

    Returns
    -------
    numpy.ndarray
        Independent same-shape float64 image containing
        `low + high - image`, in the same intensity units.

    Raises
    ------
    ValueError
        If the image is empty, outside the bounds, nonfinite or
        contains integers outside the supported exact input range.
    TypeError
        If the dtype is unsupported.

    Notes
    -----
    Every pixel is inverted independently. No normalization, clipping
    or calibration is applied. The input is unchanged and the output
    is the only full-size floating buffer. Endpoint checks use a
    temporary Boolean mask. Float64 rounding can
    compress small differences in very wide intensity intervals.
    Inversion also reverses the polarity of noise and other artifacts.

    Examples
    --------
    Use `{"method": "intensity_inversion", "scope": "plane", "low": 0, "high": 4095}`
    for 12-bit counts from a calibrated zero.
    """
    if image.dtype.kind not in "buif" or image.dtype.itemsize > 8:
        raise TypeError("intensity_inversion requires Boolean, integer or float inputs up to 64 bits.")
    if image.size == 0:
        raise ValueError("intensity_inversion requires a nonempty image.")
    minimum, maximum = image.min(), image.max()
    if image.dtype.kind in "ui" and (int(minimum) < -2**53 or int(maximum) > 2**53):
        raise ValueError("intensity_inversion integer input must be in [-2**53, 2**53].")
    if not low <= minimum <= maximum <= high:
        raise ValueError("intensity_inversion requires finite image values inside [low, high].")

    if low < 0 < high:
        # Opposite signs make the sum safe even when the interval span overflows.
        output = np.subtract(low + high, image, dtype=np.float64)
    elif high <= 0:
        output = np.subtract(low, image, dtype=np.float64)
        output += high
    else:
        output = np.subtract(high, image, dtype=np.float64)
        output += low
    if minimum == low:
        output[image == minimum] = high
    if maximum == high:
        output[image == maximum] = low
    return output


def dtype_range_to_float32(image):
    """Convert a prepared image using scikit-image's float32 convention.

    Parameters
    ----------
    image : numpy.ndarray
        A real YX image, CYX plane, or ZCYX volume. Supports Boolean,
        signed and unsigned 8- to 64-bit integers, and float16,
        float32, and float64.

    Returns
    -------
    numpy.ndarray
        Same-shaped float32 values. Unsigned integers use their dtype
        maximum to map to [0, 1]. Signed integers use their positive
        maximum and clip at -1. Floating values retain their units
        and can be outside the unit interval.

    Notes
    -----
    Each selected channel is converted elementwise for either scope.
    The input is unchanged. An existing float32 input may be returned
    directly. Other dtypes allocate a float32 result, with a temporary
    higher-precision buffer possible for wide integer inputs. Float32
    rounding can combine distinct detector counts. Exceptional floating
    values follow scikit-image's conversion, including NaN, infinity and
    overflow on narrowing large float64 values. The intensity range
    observed in the image does not affect the conversion.

    See Also
    --------
    skimage.util.img_as_float32 : Dtype-range conversion used here.

    Examples
    --------
    Use `{"method": "dtype_range_to_float32", "scope": "plane"}`.
    """
    return img_as_float32(image)


def check_intensity_gain_args(args):
    """Resolve the scope and required positive finite intensity multiplier.

    Parameters
    ----------
    args : dict
        Intensity gain settings. Supply plane or volume scope and a
        finite positive real gain representable as a float64 scalar.

    Returns
    -------
    dict
        Independent settings with the dimensionless gain as a float.

    Raises
    ------
    ValueError
        If the configuration is invalid.
    """
    unknown = args.keys() - {"method", "scope", "gain"}
    if unknown:
        raise ValueError(f"Unknown intensity_gain arguments: {unknown!r}.")
    if args.get("scope") not in ("plane", "volume"):
        raise ValueError("intensity_gain requires scope='plane' or 'volume'.")
    gain = args.get("gain")
    if not isinstance(gain, Real) or isinstance(gain, bool) or not 0 < gain <= float(np.finfo(np.float64).max):
        raise ValueError("intensity_gain requires a finite positive gain.")
    return dict(method="intensity_gain", scope=args["scope"], gain=float(gain))


def intensity_gain(image, gain):
    """Multiply prepared intensities by a fixed dimensionless gain.

    Parameters
    ----------
    image : numpy.ndarray
        Nonempty finite YX, CYX or ZCYX intensities. Boolean, integer
        and floating dtypes up to 64 bits are accepted. Integer counts
        must lie within [-2**53, 2**53].
    gain : float
        Validated finite positive scalar. Values above one amplify
        intensities and noise. Values below one attenuate both.

    Returns
    -------
    numpy.ndarray
        Independent same-shaped output in the input intensity units.
        Float32 and float64 retain their precision. Float16 uses
        float32. Boolean and integer input use float64.

    Raises
    ------
    TypeError
        If the input dtype is unsupported.
    ValueError
        If the image is empty, nonfinite or outside the supported
        exact integer input range.
    FloatingPointError
        If the gain exceeds the output dtype's range or the product
        overflows.

    Notes
    -----
    The same gain applies independently to each pixel and selected
    channel in plane and volume scopes. The input is unchanged and
    the operation allocates one image-sized output. The gain is rounded
    to the output dtype before multiplication. Small values may
    underflow. There is no intensity offset, normalization or clipping.

    See Also
    --------
    numpy.multiply : Elementwise gain operation.

    Examples
    --------
    Use `{"method": "intensity_gain", "scope": "plane", "gain": 1.3}`.
    """
    _check_counts(image)
    dtype = np.result_type(np.float32, image.dtype) if image.dtype.kind == "f" else np.dtype("float64")
    if gain > float(np.finfo(dtype).max):
        raise FloatingPointError("intensity_gain gain exceeds the output dtype range.")
    with np.errstate(over="raise", invalid="raise"):
        return np.multiply(image, dtype.type(gain), dtype=dtype)


def check_intensity_clip_args(args):
    """Resolve the scope and required finite clipping interval.

    Parameters
    ----------
    args : dict
        Clipping settings. Supply plane or volume scope with explicit
        lower and upper endpoints in the input intensity units.

    Returns
    -------
    dict
        Independent settings with both bounds as float scalars.

    Raises
    ------
    ValueError
        If settings are invalid or the interval is inverted.
    """
    unknown = args.keys() - {"method", "scope", "lower", "upper"}
    if unknown:
        raise ValueError(f"Unknown intensity_clip arguments: {unknown!r}.")
    if args.get("scope") not in ("plane", "volume"):
        raise ValueError("intensity_clip requires scope='plane' or 'volume'.")
    lower, upper = args.get("lower"), args.get("upper")
    if any(not isinstance(bound, Real) or isinstance(bound, bool) for bound in (lower, upper)):
        raise ValueError("intensity_clip requires explicit real lower and upper bounds.")
    if any(isinstance(bound, (int, np.integer)) and abs(int(bound)) > 2**53 for bound in (lower, upper)):
        raise ValueError("intensity_clip integer bounds must be in [-2**53, 2**53].")
    lower, upper = float(lower), float(upper)
    if not np.isfinite(lower) or not np.isfinite(upper) or lower > upper:
        raise ValueError("intensity_clip requires finite lower <= upper.")
    return dict(method="intensity_clip", scope=args["scope"], lower=lower, upper=upper)


def intensity_clip(image, lower, upper):
    """Clamp prepared intensities to explicit endpoints in the same units.

    Parameters
    ----------
    image : numpy.ndarray
        Nonempty finite YX, CYX or ZCYX intensities. Boolean, integer
        and floating types up to 64 bits are accepted. Integer counts
        must lie within [-2**53, 2**53].
    lower, upper : float
        Validated finite endpoints in input units, with lower <= upper.
        Equal endpoints produce a constant image.

    Returns
    -------
    numpy.ndarray
        Independent same-shaped output. Float32 and float64 retain
        their precision. Float16 uses float32. Boolean and integer
        input use float64 so fractional bounds are representable.

    Raises
    ------
    TypeError
        If the input dtype is unsupported.
    ValueError
        If the image is empty, nonfinite or outside the supported
        exact integer input range.
    FloatingPointError
        If an endpoint lies outside the output dtype's finite range.

    Notes
    -----
    Each selected channel is clipped elementwise in plane or volume
    scope. The input is unchanged and one output buffer is allocated.
    Endpoints are rounded to the output dtype. In-range intensities
    retain their values. Clipping discards differences beyond either
    endpoint. It uses no observed image statistics.

    See Also
    --------
    numpy.clip : Elementwise clamping operation.

    Examples
    --------
    Use `{"method": "intensity_clip", "scope": "plane", "lower": 0, "upper": 1}`.
    """
    _check_counts(image)
    dtype = np.result_type(np.float32, image.dtype) if image.dtype.kind == "f" else np.dtype("float64")
    limit = float(np.finfo(dtype).max)
    if lower < -limit or upper > limit:
        raise FloatingPointError("intensity_clip bounds exceed the output dtype range.")
    return np.clip(image, dtype.type(lower), dtype.type(upper), dtype=dtype)
