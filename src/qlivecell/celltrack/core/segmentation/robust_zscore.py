import numpy as np
from scipy.special import ndtri


_NORMAL_MAD = ndtri(0.75)


def robust_zscore_normalizer(image, scope):
    """Standardize fluorescence intensities using the median and MAD.

    Parameters
    ----------
    image : numpy.ndarray
        YX or CYX plane, or ZCYX observation. Accept finite Boolean,
        integer and floating intensities through 64 bits. Integer
        counts must lie in [-2**53, 2**53] for exact float64 conversion.
    scope : {"plane", "volume"}
        Estimate moments independently per YX plane or over ZYX for
        one time point. Each channel uses its own median and MAD.

    Returns
    -------
    numpy.ndarray
        Same-shaped independent float64 image with dimensionless
        signed output. The result is (x - median) / MAD times the
        0.75 quantile of a standard normal distribution. A constant
        region maps to zero.

    Raises
    ------
    ValueError
        If the layout is unsuitable, intensities are empty or nonfinite,
        integer conversion loses precision or a nonconstant region has
        zero MAD.
    TypeError
        If the dtype is unsupported.
    FloatingPointError
        If standardization arithmetic overflows.

    Notes
    -----
    The scale is consistent with the normal standard deviation at the
    population level. Outliers affect the median and MAD less than the
    mean and standard deviation. Quantized or background-dominated
    images can have zero MAD with meaningful nonconstant signal. The
    input is unchanged. Exact reductions use a workspace per plane or
    channel volume. No time, neighboring channel or calibration data
    enters the calculation.

    See Also
    --------
    scipy.stats.median_abs_deviation : Median absolute deviation and
        normal-consistent scaling.

    Examples
    --------
    Use `{"method": "robust_zscore_normalizer", "scope": "plane"}` to
    standardize each plane before inference.
    """
    if scope == "plane" and image.ndim in (2, 3, 4):
        stack = image[(None,) * (4 - image.ndim)]
    elif scope == "volume" and image.ndim == 4:
        stack = image
    else:
        raise ValueError("Robust Z-score plane scope requires YX, CYX or ZCYX; volume scope requires ZCYX.")
    if image.size == 0:
        raise ValueError("Robust Z-score requires nonempty intensities.")
    if image.dtype.kind not in "buif" or image.dtype.itemsize > 8:
        raise TypeError("Robust Z-score requires Boolean, integer or floating intensities through 64 bits.")
    output = np.empty(stack.shape, dtype=np.float64)
    for channel in range(stack.shape[1]):
        regions = stack[:, channel] if scope == "plane" else stack[:, channel][None]
        results = output[:, channel] if scope == "plane" else output[:, channel][None]
        for region, result in zip(regions, results):
            _standardize_region(region, result)
    return output.reshape(image.shape)


def _standardize_region(region, output):
    """Write the normal-consistent robust Z-score of one spatial region.

    Parameters
    ----------
    region : numpy.ndarray
        Native YX or ZYX image of a single channel, left unchanged.
    output : numpy.ndarray
        Preallocated same-shaped float64 destination. A separate
        workspace selects the central samples and then holds absolute
        deviations for computing the MAD.

    Raises
    ------
    ValueError
        If the region is nonfinite, loses integer precision on conversion,
        or is nonconstant with zero MAD.
    FloatingPointError
        If median, centering or division arithmetic overflows.
    """
    minimum, maximum = region.min(), region.max()
    if not np.isfinite(minimum) or not np.isfinite(maximum):
        raise ValueError("Robust Z-score requires finite intensities.")
    if region.dtype.kind in "ui" and (int(minimum) < -2**53 or int(maximum) > 2**53):
        raise ValueError("Robust Z-score integer counts must be in [-2**53, 2**53].")
    if minimum == maximum:
        output.fill(0)
        return

    with np.errstate(over="raise", invalid="raise"):
        output[...] = region
        lower_index = (output.size - 1) // 2
        upper_index = output.size // 2
        samples = output.flatten()
        samples.partition((lower_index, upper_index))
        lower, upper = samples[lower_index], samples[upper_index]
        del samples
        # Center before taking the half-step so the median of adjacent
        # wide integer counts need not be representable on the native scale.
        output -= lower
        output -= (upper - lower) / 2
        mad = np.median(np.abs(output), overwrite_input=True)
        if mad == 0:
            raise ValueError("Robust Z-score is undefined for nonconstant intensities with zero MAD.")
        if mad < 1:
            output /= mad
            output *= _NORMAL_MAD
        else:
            output *= _NORMAL_MAD
            output /= mad
