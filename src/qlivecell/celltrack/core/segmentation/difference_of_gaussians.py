import numpy as np

from .gaussian import check_gaussian_args, gaussian


def check_difference_of_gaussians_args(args, voxel_size, spatial_shape, make_isotropic):
    """Resolve two ordered Gaussian scales on the same spatial axes.

    Parameters
    ----------
    args : dict
        Gaussian settings with required `low_sigma` and `high_sigma`
        instead of `sigma`. Both use the same units and boundary settings.
    voxel_size : tuple of float or None
        Voxel sizes in micrometres in ZYX order.
    spatial_shape : tuple of int or None
        Observation ZYX dimensions when known.
    make_isotropic : bool
        Whether legacy Z resampling precedes preprocessing.

    Returns
    -------
    dict
        Independent settings with both scale tuples in native samples.

    Raises
    ------
    ValueError
        If the configuration is invalid or the scale ordering is invalid.
    """
    blur = args.copy()
    low = blur.pop("low_sigma", None)
    high = blur.pop("high_sigma", None)
    if "sigma" in blur:
        raise ValueError("difference_of_gaussians requires low_sigma and high_sigma instead of sigma.")
    operation = check_gaussian_args(dict(blur, sigma=low), voxel_size, spatial_shape, make_isotropic)
    high = check_gaussian_args(dict(blur, sigma=high), voxel_size, spatial_shape, make_isotropic)["sigma"]
    low = operation.pop("sigma")
    if low == high or any(a > b for a, b in zip(low, high)):
        raise ValueError("difference_of_gaussians requires low_sigma <= high_sigma, with at least one smaller axis.")
    operation.update(method="difference_of_gaussians", low_sigma=low, high_sigma=high)
    return operation


def difference_of_gaussians(image, scope, low_sigma, high_sigma, truncate, mode, cval):
    """Enhance intermediate spatial scales by subtracting two Gaussian blurs.

    Parameters
    ----------
    image : numpy.ndarray
        CYX plane or ZCYX observation of finite Boolean, integer or
        floating intensities through 64 bits. Integer counts must lie
        in [-2**53, 2**53].
    scope : {"plane", "volume"}
        Blur YX independently per plane or a single ZYX observation
        per channel. Neither scope filters across channels or time.
    low_sigma, high_sigma : tuple of float
        Resolved Gaussian sigmas in native YX or ZYX samples. The
        configuration accepts the same units as Gaussian filtering.
    truncate : float
        Gaussian kernel extent in standard deviations.
    mode : {"reflect", "nearest", "mirror", "wrap", "constant"}
        Boundary extension for both blurs.
    cval : float
        Constant padding intensity, in the input units.

    Returns
    -------
    numpy.ndarray
        Independent float64 image of the same shape. The signed,
        unclipped output in input units is the smaller-scale blur
        minus the larger-scale blur.

    Raises
    ------
    ValueError
        If a volume step receives a plane, intensities are empty,
        nonfinite or converted integer values would lose precision.
    TypeError
        If the input dtype is unsupported.
    FloatingPointError
        If convolution or subtraction produces nonfinite values.

    Notes
    -----
    Two spatial filter buffers are used, and one holds the result.
    Native pixels are unchanged. Variation finer than the lower scale
    and broader than the higher scale is suppressed. Halo polarity
    and apparent object extent can differ from the input. On coarse
    grids, scales below the sampled kernel resolution can give the same
    kernel. The result is a contrast image, not a restored intensity.

    Examples
    --------
    Use `{"method": "difference_of_gaussians", "scope": "plane",
    "low_sigma": 1, "high_sigma": 4, "sigma_units": "px"}`.
    """
    if scope == "volume" and image.ndim != 4:
        raise ValueError("Volume difference_of_gaussians requires a ZCYX observation.")
    if image.size == 0:
        raise ValueError("difference_of_gaussians requires nonempty intensities.")
    if image.dtype.kind not in "buif" or image.dtype.itemsize > 8:
        raise TypeError("difference_of_gaussians requires Boolean, integer or float inputs through 64 bits.")
    minimum, maximum = image.min(), image.max()
    if not np.isfinite(minimum) or not np.isfinite(maximum):
        raise ValueError("difference_of_gaussians requires finite intensities.")
    if image.dtype.kind in "ui" and (int(minimum) < -2**53 or int(maximum) > 2**53):
        raise ValueError("difference_of_gaussians integer input must be in [-2**53, 2**53].")
    detail = gaussian(image, scope, low_sigma, truncate, mode, cval, output_dtype=np.float64)
    broad = gaussian(image, scope, high_sigma, truncate, mode, cval, output_dtype=np.float64)
    with np.errstate(over="raise", invalid="raise"):
        detail -= broad
    if not np.isfinite(detail.min()) or not np.isfinite(detail.max()):
        raise FloatingPointError("difference_of_gaussians produced nonfinite intensities.")
    return detail
