from math import exp, isfinite

import numpy as np

from .gaussian import check_gaussian_args, gaussian


def _check_effective_smoothing(sigma, truncate, shape):
    """Require at least one sampled Gaussian neighbour on a spatial axis.

    Parameters
    ----------
    sigma : tuple of float
        Calibrated Gaussian sigmas in native sampling units.
    truncate : float
        Kernel extent in standard deviations.
    shape : tuple of int or None
        Spatial sizes in sigma order, or None when unknown.

    Raises
    ------
    ValueError
        If every axis is a singleton, has a zero discrete kernel radius,
        or has vanishing off-centre weights in SciPy's float64 kernel.
    """
    sizes = (None,) * len(sigma) if shape is None else shape
    # SciPy uses int(truncate * sigma + 0.5) and a separable float64 kernel.
    if not any((size is None or size > 1) and s > 1e-15
               and truncate * s + 0.5 >= 1 and exp(-0.5 / (s * s)) > 0
               for s, size in zip(sigma, sizes)):
        raise ValueError("gaussian_background requires at least one spatial axis with effective Gaussian smoothing.")


def check_gaussian_background_args(args, voxel_size, spatial_shape, make_isotropic):
    """Resolve Gaussian background parameters and check the sampled support.

    Parameters
    ----------
    args : dict
        Gaussian settings accepted by `check_gaussian_args`, including
        required `sigma` and `scope`. `clip` is a boolean, default False.
        When True it clips negative residuals to zero.
    voxel_size : tuple of float or None
        Resolved spacings in micrometres in ZYX order.
    spatial_shape : tuple of int or None
        Native ZYX observation shape when known.
    make_isotropic : bool
        Whether legacy Z resampling precedes preprocessing.

    Returns
    -------
    dict
        Independent settings with sigma in native sampling units and an
        explicit clipping policy.

    Raises
    ------
    ValueError
        If the configuration is invalid or the resolved kernel would leave
        every spatial axis unsmoothed.
    """
    gaussian_args = args.copy()
    clip = gaussian_args.pop("clip", False)
    if not isinstance(clip, bool):
        raise ValueError("gaussian_background clip must be True or False.")
    operation = check_gaussian_args(gaussian_args, voxel_size, spatial_shape, make_isotropic)
    sigma = operation["sigma"]
    shape = spatial_shape[-len(sigma):] if spatial_shape is not None else None
    _check_effective_smoothing(sigma, operation["truncate"], shape)
    operation.update(method="gaussian_background", clip=clip)
    return operation


def gaussian_background(image, scope, sigma, truncate, mode, cval, clip):
    """Subtract a Gaussian estimate of low-frequency background intensity.

    Parameters
    ----------
    image : numpy.ndarray
        Selected model input in CYX plane or ZCYX observation order.
    scope : {"plane", "volume"}
        Filter YX per plane or ZYX per observation. Processing is independent
        for each channel and time point.
    sigma : tuple of float
        Validated spatial sigmas in native samples in YX or ZYX order.
    truncate : float
        Kernel extent in standard deviations.
    mode : {"reflect", "nearest", "mirror", "wrap", "constant"}
        Gaussian boundary extension.
    cval : float
        Constant padding intensity in the current image units.
    clip : bool
        If True, replace negative residuals with zero after subtraction.

    Returns
    -------
    numpy.ndarray
        Independent residual array in the input intensity units. Boolean,
        8-bit integer and float16 inputs use float32 unless the mode is
        constant. All other supported cases use float64. Only the explicit
        clipping option removes negative residuals.

    Raises
    ------
    TypeError
        If the input dtype is unsupported by Gaussian filtering.
    ValueError
        If the actual shape has no effective spatial smoothing, a volume
        operation receives a plane, or intensities are nonfinite or are
        integers outside the contiguous exact float64 interval.
    FloatingPointError
        If the floating background or residual cannot be represented.

    Notes
    -----
    A normalized Gaussian convolution also includes foreground intensity.
    Bright objects can raise the estimate around them, creating negative
    residuals. Broad structures can be attenuated. Boundary effects depend
    on padding. Very large offsets can still lose small residuals through
    floating-point cancellation. Subtraction and clipping reuse the owned
    Gaussian output. The reference image is unchanged.
    """
    if scope == "volume" and image.ndim != 4:
        raise ValueError("Volume gaussian_background requires a ZCYX observation.")
    shape = image.shape[-2:] if scope == "plane" else (image.shape[0], *image.shape[-2:])
    _check_effective_smoothing(sigma, truncate, shape)
    dtype = image.dtype
    if dtype.kind == "f" and dtype.itemsize <= 8 and not (isfinite(image.min()) and isfinite(image.max())):
        raise ValueError("gaussian_background requires finite image intensities.")
    if dtype.kind in "iu" and dtype.itemsize == 8:
        if int(image.min()) < -(2**53) or int(image.max()) > 2**53:
            raise ValueError("gaussian_background requires 64-bit integers within [-2**53, 2**53].")
    narrow = dtype.itemsize == 1 or dtype == np.dtype(np.float16)
    precision = np.float32 if narrow and mode != "constant" else np.float64
    background = gaussian(image, scope, sigma, truncate, mode, cval, output_dtype=precision)
    with np.errstate(over="raise", invalid="raise"):
        np.subtract(image, background, out=background)
    if not (isfinite(background.min()) and isfinite(background.max())):
        raise FloatingPointError("gaussian_background produced nonfinite residuals.")
    if clip:
        np.maximum(background, 0, out=background)
    return background
