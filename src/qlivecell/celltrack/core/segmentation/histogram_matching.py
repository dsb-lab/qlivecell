import numpy as np
from skimage.exposure import match_histograms


def check_histogram_matching_args(args):
    """Validate the reference layout and take an independent reference copy.

    Parameters
    ----------
    args : dict
        Unresolved settings using the parameters of `histogram_matching`.

    Returns
    -------
    dict
        Independent settings with a float64 reference histogram image.

    Raises
    ------
    ValueError
        If the configuration or reference is invalid.
    TypeError
        If the reference dtype is unsupported.
    """
    unknown = args.keys() - {"method", "scope", "reference"}
    if unknown:
        raise ValueError(f"Unknown histogram_matching arguments: {unknown!r}.")
    scope = args.get("scope")
    if scope not in ("plane", "volume"):
        raise ValueError("histogram_matching requires scope='plane' or scope='volume'.")
    reference = args.get("reference")
    ndim = 3 if scope == "plane" else 4
    if not isinstance(reference, np.ndarray) or reference.ndim != ndim:
        raise ValueError("histogram_matching requires a CYX plane or ZCYX volume reference matching the scope.")
    _check_histogram_values(reference)
    return dict(method="histogram_matching", scope=scope, reference=reference.astype(np.float64))


def histogram_matching(image, scope, reference):
    """Map fluorescence quantiles onto an explicitly chosen reference.

    Parameters
    ----------
    image : numpy.ndarray
        YX or CYX plane, or ZCYX observation. Accept finite Boolean,
        integer and floating intensities through 64 bits. Integer
        counts must lie in [-2**53, 2**53].
    scope : {"plane", "volume"}
        Estimate empirical distributions per YX plane or per ZYX
        channel volume at one time point.
    reference : numpy.ndarray
        Required CYX plane for plane scope or ZCYX observation for
        volume scope, in the same channel order as the prepared
        segmentation image. Spatial dimensions may differ. The
        plane reference is reused across Z in plane scope.

    Returns
    -------
    numpy.ndarray
        Same-shaped independent float64 image, in the reference
        intensity units. Scikit-image interpolates the inverse
        reference CDF at the source cumulative probabilities.

    Raises
    ------
    ValueError
        If source intensities are invalid or the scope or reference
        channel count does not match.
    TypeError
        If the input dtype is unsupported.
    FloatingPointError
        If interpolation between extreme reference values overflows.

    Notes
    -----
    The operation changes intensity distributions, including genuine
    biological differences. Choose comparable tissue and acquisition
    conditions. Tied source values remain tied. A constant source maps
    to the largest reference value. Each call uses a sortable spatial
    region and inverse index workspace. Float64 avoids a dense count
    array proportional to the largest unsigned observation. The source
    and reference arrays remain intact, and no calibration is required.

    See Also
    --------
    skimage.exposure.match_histograms : Empirical CDF interpolation.

    Examples
    --------
    For a single-channel reference plane `ref_yx`, use
    `{"method": "histogram_matching", "scope": "plane", "reference": ref_yx[None]}`.
    """
    if scope == "plane" and image.ndim in (2, 3, 4):
        stack = image[(None,) * (4 - image.ndim)]
    elif scope == "volume" and image.ndim == 4:
        stack = image
    else:
        raise ValueError("Histogram matching plane scope requires YX, CYX or ZCYX; volume scope requires ZCYX.")
    channel_axis = 0 if scope == "plane" else 1
    if stack.shape[1] != reference.shape[channel_axis]:
        raise ValueError("Histogram matching reference and input must have the same number of channels.")
    output = np.empty(stack.shape, dtype=np.float64)
    for channel in range(stack.shape[1]):
        regions = stack[:, channel] if scope == "plane" else stack[:, channel][None]
        results = output[:, channel] if scope == "plane" else output[:, channel][None]
        target = reference[channel] if scope == "plane" else reference[:, channel]
        for region, result in zip(regions, results):
            _check_histogram_values(region)
            result[...] = match_histograms(region.astype(np.float64, copy=False), target)
            if not np.isfinite(result.min()) or not np.isfinite(result.max()):
                raise FloatingPointError("Histogram matching interpolation exceeded the finite float64 range.")
    return output.reshape(image.shape)


def _check_histogram_values(image):
    """Validate the empirical sample without mutating or copying it.

    Parameters
    ----------
    image : numpy.ndarray
        Nonempty source or reference intensities. Integer samples must
        remain exact in the float64 histogram matching calculation.

    Raises
    ------
    ValueError
        If intensities are empty, nonfinite or lose integer precision.
    TypeError
        If the dtype is unsupported.
    """
    if image.dtype.kind not in "buif" or image.dtype.itemsize > 8:
        raise TypeError("Histogram matching requires Boolean, integer or floating intensities through 64 bits.")
    if image.size == 0:
        raise ValueError("Histogram matching requires nonempty intensities.")
    minimum, maximum = image.min(), image.max()
    if not np.isfinite(minimum) or not np.isfinite(maximum):
        raise ValueError("Histogram matching requires finite intensities.")
    if image.dtype.kind in "ui" and (int(minimum) < -2**53 or int(maximum) > 2**53):
        raise ValueError("Histogram matching integer counts must be in [-2**53, 2**53].")
