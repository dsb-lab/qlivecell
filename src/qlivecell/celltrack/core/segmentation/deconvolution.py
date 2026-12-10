from numbers import Integral

import numpy as np
from skimage.restoration import richardson_lucy

from .illumination import _check_counts


def check_deconvolution_args(args, spatial_shape, make_isotropic):
    """Validate and normalize a supplied native-grid point-spread function.

    Parameters
    ----------
    args : dict
        Unresolved settings using `deconvolution` parameters.
    spatial_shape : tuple of int or None
        Expected native ZYX shape, if known.
    make_isotropic : bool
        Whether legacy Z resampling precedes preprocessing.

    Returns
    -------
    dict
        Independent settings with the float64 PSF normalized to unit sum.

    Raises
    ------
    ValueError
        If settings, sampling dimensions, or calibration values are invalid.
    """
    unknown = args.keys() - {"method", "scope", "psf", "num_iter"}
    if unknown:
        raise ValueError(f"Unknown deconvolution arguments: {unknown!r}.")
    scope = args.get("scope")
    if scope not in ("plane", "volume"):
        raise ValueError("deconvolution requires scope='plane' or scope='volume'.")
    if scope == "volume" and make_isotropic:
        raise ValueError("Volume deconvolution requires a PSF on the native Z sampling grid.")
    ndim = 2 if scope == "plane" else 3
    psf = args.get("psf")
    if (not isinstance(psf, np.ndarray) or psf.ndim != ndim or any(size % 2 == 0 for size in psf.shape)
            or psf.dtype.kind not in "iuf" or psf.dtype.itemsize > 8):
        raise ValueError("deconvolution psf must be a real NumPy array with odd lengths in YX or ZYX order.")
    if not np.isfinite(psf).all() or psf.min() < 0 or psf.max() <= 0:
        raise ValueError("deconvolution psf must be finite, nonnegative and have positive mass.")
    if spatial_shape is not None and any(size > length for size, length in zip(psf.shape, spatial_shape[-ndim:])):
        raise ValueError("deconvolution psf must fit the image.")
    num_iter = args.get("num_iter", 10)
    if not isinstance(num_iter, Integral) or isinstance(num_iter, bool) or num_iter < 1:
        raise ValueError("deconvolution num_iter must be a positive integer.")
    psf = np.divide(psf, psf.max(), dtype=np.float64)
    psf /= psf.sum()
    return dict(method="deconvolution", scope=scope, psf=psf, num_iter=int(num_iter))


def deconvolution(image, scope, psf, num_iter):
    """Apply Richardson–Lucy restoration with a calibrated optical PSF.

    Parameters
    ----------
    image : numpy.ndarray
        YX or CYX plane, or ZCYX observation of finite, nonnegative
        intensities. Integer counts must lie in [0, 2**53].
    scope : {"plane", "volume"}
        Filter YX per plane or a single ZYX channel volume. One
        PSF is shared by the supplied channels, so calibrate only
        for channels with a comparable point-spread function.
    psf : numpy.ndarray
        Centered YX or ZYX PSF sampled on the same spatial grid as
        the data, including anisotropic voxel dimensions. Configure
        real nonnegative odd-sized support. Normalized to unit sum
        during configuration.
    num_iter : int
        Positive iteration count. Defaults to 10 in the configuration.
        Early stopping regularizes the estimate.

    Returns
    -------
    numpy.ndarray
        Independent float64 image matching the input shape and current
        intensity units. No intensity clipping or rescaling is applied.

    Raises
    ------
    ValueError
        If layout, PSF coverage or intensity values are invalid.
    TypeError
        If the input dtype is unsupported.
    FloatingPointError
        If restoration yields nonfinite values.

    Notes
    -----
    The scikit-image solver assumes a spatially invariant blur and uses
    same-size convolution with zero extension, a positive initial
    estimate and its internal denominator offset. Boundary intensities
    can be biased. More iterations amplify noise and model mismatch
    and can generate artifacts. Plane scope does not model axial blur.
    Calculation uses iterative convolution workspaces for one spatial
    region at a time and leaves the input unchanged.

    See Also
    --------
    skimage.restoration.richardson_lucy : Poisson image restoration.

    Examples
    --------
    Use `{"method": "deconvolution", "scope": "plane", "psf": psf_yx,
    "num_iter": 10}` when the measured PSF samples match the image.
    """
    if scope == "plane" and image.ndim in (2, 3, 4):
        stack = image[(None,) * (4 - image.ndim)]
    elif scope == "volume" and image.ndim == 4:
        stack = image
    else:
        raise ValueError("Deconvolution plane scope requires YX, CYX or ZCYX; volume scope requires ZCYX.")
    _check_counts(image)
    if image.min() < 0:
        raise ValueError("Richardson–Lucy deconvolution requires nonnegative input.")
    shape = stack.shape[-2:] if scope == "plane" else (stack.shape[0], *stack.shape[-2:])
    if any(size > length for size, length in zip(psf.shape, shape)):
        raise ValueError("deconvolution psf must fit the image.")

    output = np.empty(stack.shape, dtype=np.float64)
    for channel in range(stack.shape[1]):
        regions = stack[:, channel] if scope == "plane" else stack[:, channel][None]
        results = output[:, channel] if scope == "plane" else output[:, channel][None]
        for region, result in zip(regions, results):
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                result[...] = richardson_lucy(
                    region.astype(np.float64, copy=False), psf, num_iter=num_iter, clip=False
                )
            if not np.isfinite(result.min()) or not np.isfinite(result.max()):
                raise FloatingPointError("Richardson–Lucy deconvolution produced nonfinite values.")
    return output.reshape(image.shape)
