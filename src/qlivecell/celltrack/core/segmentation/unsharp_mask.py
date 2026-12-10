from math import isfinite
from numbers import Real

import numpy as np

from .gaussian_background import check_gaussian_background_args, gaussian_background


def check_unsharp_mask_args(args, voxel_size, spatial_shape, make_isotropic):
    """Resolve unsharp masking's Gaussian blur and nonnegative strength.

    Parameters
    ----------
    args : dict
        Gaussian settings accepted by `check_gaussian_args`, with
        optional finite nonnegative `amount` (default 1).
    voxel_size : tuple of float or None
        Voxel sizes in micrometres in ZYX order.
    spatial_shape : tuple of int or None
        Native ZYX observation shape when known.
    make_isotropic : bool
        Whether legacy Z resampling precedes preprocessing.

    Returns
    -------
    dict
        Independent settings with sigma in spatial samples.

    Raises
    ------
    ValueError
        If the configuration is invalid or the blur has no effect.
    """
    blur = args.copy()
    amount = blur.pop("amount", 1.0)
    if "clip" in blur:
        raise ValueError("unsharp_mask preserves signed intensities and does not accept clip.")
    if not isinstance(amount, Real) or isinstance(amount, bool) or not isfinite(amount) or amount < 0:
        raise ValueError("unsharp_mask amount must be finite and nonnegative.")
    operation = check_gaussian_background_args(blur, voxel_size, spatial_shape, make_isotropic)
    operation.pop("clip")
    operation.update(method="unsharp_mask", amount=float(amount))
    return operation


def unsharp_mask(image, scope, sigma, truncate, mode, cval, amount):
    """Sharpen boundaries by adding a weighted Gaussian residual.

    Parameters
    ----------
    image : numpy.ndarray
        CYX plane or ZCYX observation. Accept finite real intensities
        supported by `gaussian_background`.
    scope : {"plane", "volume"}
        Blur YX independently per plane or a single ZYX observation
        per channel. No channel or temporal smoothing is applied.
    sigma : tuple of float
        Calibrated blur standard deviations in spatial sample units,
        in YX or ZYX order. The configuration accepts physical or
        sample units as in Gaussian filtering.
    truncate : float
        Extent of the Gaussian kernel in standard deviations.
    mode : {"reflect", "nearest", "mirror", "wrap", "constant"}
        Gaussian boundary extension.
    cval : float
        Constant padding intensity, in the input units.
    amount : float
        Finite nonnegative multiplier of the detail image. Defaults
        to 1 in the configuration.

    Returns
    -------
    numpy.ndarray
        Independent same-shape array in input units, containing
        `image + amount * (image - gaussian(image))`. The output is
        signed and unclipped. Boolean, 8-bit integers and float16
        produce float32 unless padding is constant. Otherwise the
        result uses float64.

    Raises
    ------
    ValueError
        If the blur has no effective spatial support, the scope is
        incompatible with the image, or the input is invalid.
    TypeError
        If the input dtype is unsupported.
    FloatingPointError
        If the residual or sharpened image overflows.

    Notes
    -----
    Uses the existing Gaussian subtraction buffer for the output and
    leaves the input intact. Increasing the strength amplifies some
    noise and can cause bright or dark halos. Sharpening is a contrast
    change; it does not invert the optical point-spread function.

    Examples
    --------
    Use `{"method": "unsharp_mask", "scope": "plane", "sigma": 2,
    "sigma_units": "px", "amount": 0.6}` to add part of the detail
    extracted at a two-pixel blur scale.
    """
    detail = gaussian_background(image, scope, sigma, truncate, mode, cval, clip=False)
    with np.errstate(over="raise", invalid="raise"):
        np.multiply(detail, amount, dtype=np.float64, out=detail)
        np.add(image, detail, out=detail)
    return detail
