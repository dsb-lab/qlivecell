import numpy as np


def minmax_normalizer(image, scope):
    """Scale observed fluorescence intensities to the interval [0, 1].

    Parameters
    ----------
    image : numpy.ndarray
        A CYX plane or ZCYX observation. Plane scope also accepts YX.
        Supported types are Boolean, integers through 64 bits, and
        float16, float32 and float64. Supply one observation at a time.
    scope : {"plane", "volume"}
        Compute bounds independently over YX for each plane and channel,
        or over ZYX for each channel of a ZCYX observation. No physical
        calibration or boundary padding is used.

    Returns
    -------
    numpy.ndarray
        An independent array of the same shape. Boolean, up to 16-bit
        integers, float16 and float32 produce float32. Wider integers
        and float64 produce float64. Constant regions map to zero.

    Raises
    ------
    ValueError
        If a spatial reduction is empty or floating input is nonfinite.
    TypeError
        If the input dtype is unsupported.

    Notes
    -----
    Subtract the observed minimum and divide by the range without an
    epsilon. A single extreme pixel sets an endpoint. Nearly blank
    nonconstant channels can amplify noise, and independently scaled
    regions lose their original relative intensities. Use temporarily
    for segmentation and retain native data for intensity measurements.

    The operation allocates one image-sized output and small arrays
    for bounds. Wide integer differences are formed before floating
    conversion. Rounding can merge nearby normalized values for very
    wide ranges. Opposite-sign floating bounds are halved if their
    span would overflow.

    Examples
    --------
    >>> minmax_normalizer(np.array([[20, 25, 30]]), "plane")
    array([[0. , 0.5, 1. ]])
    """
    axes = (-2, -1) if scope == "plane" else (0, 2, 3)
    minimum, maximum = _minmax_bounds(image, axes)
    return _apply_minmax(image, minimum, maximum)


def _minmax_bounds(image, axes):
    """Reduce spatial axes to broadcastable bounds in the input dtype.

    Parameters
    ----------
    image : numpy.ndarray
        Selected image or channel.
    axes : tuple of int or None
        Spatial axes to reduce. None reduces a whole selected channel.

    Returns
    -------
    minimum, maximum : numpy.ndarray
        Observed finite extrema with reduced dimensions kept as singletons.

    Raises
    ------
    ValueError
        If a reduction is empty or includes nonfinite values.
    TypeError
        If the input dtype is unsupported.
    """
    if image.dtype.kind not in "biuf" or image.dtype.itemsize > 8:
        raise TypeError(f"Unsupported min-max normalization dtype {image.dtype}.")
    minimum = np.min(image, axis=axes, keepdims=True)
    maximum = np.max(image, axis=axes, keepdims=True)
    if not (np.all(np.isfinite(minimum)) and np.all(np.isfinite(maximum))):
        raise ValueError("Min-max normalization requires finite intensities.")
    return minimum, maximum


def _apply_minmax(image, minimum, maximum):
    """Scale into one output buffer using broadcastable native bounds.

    Parameters
    ----------
    image : numpy.ndarray
        Plane or observation to normalize, left intact.
    minimum, maximum : numpy.ndarray
        Bounds already calculated in the native dtype. For streaming,
        these describe the whole selected volume.

    Returns
    -------
    numpy.ndarray
        Independent float32 or float64 image following the dtype rules
        of `minmax_normalizer`.
    """
    kind = image.dtype.kind
    wide = image.dtype.itemsize > (4 if kind == "f" else 2)
    dtype = np.float64 if wide else np.float32
    output = np.empty(image.shape, dtype=dtype)

    if kind in "iu" and image.dtype.itemsize == 8:
        # Modulo subtraction gives the exact nonnegative difference for
        # signed inputs as well, including a span larger than int64's maximum.
        span = np.subtract(maximum, minimum, dtype=np.uint64, casting="unsafe").astype(dtype)
        np.subtract(image, minimum, dtype=np.uint64, out=output, casting="unsafe")
    else:
        minimum = minimum.astype(dtype, copy=False)
        maximum = maximum.astype(dtype, copy=False)
        with np.errstate(over="ignore"):
            span = maximum - minimum
        if np.any(np.isinf(span)):
            # Apply the same power-of-two factor to the samples and endpoints.
            scale = np.where(np.isinf(span), dtype(0.5), dtype(1))
            minimum = minimum * scale
            span = maximum * scale - minimum
            np.multiply(image, scale, out=output)
            np.subtract(output, minimum, out=output)
        else:
            np.subtract(image, minimum, out=output)

    # A constant region already contains only zeros after subtraction.
    np.divide(output, span, out=output, where=span != 0)
    return output
