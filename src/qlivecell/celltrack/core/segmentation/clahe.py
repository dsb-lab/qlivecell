from numbers import Integral, Real

import numpy as np
from skimage.exposure import equalize_adapthist


def check_clahe_args(args):
    """Validate CLAHE scope, contextual tile shape and histogram settings.

    Parameters
    ----------
    args : dict
        Unresolved settings using the parameters of `clahe`.

    Returns
    -------
    dict
        Independent settings with the tile size expressed in axis order.

    Raises
    ------
    ValueError
        If the scope, tile shape or histogram settings are invalid.
    """
    unknown = args.keys() - {"method", "scope", "kernel_size", "clip_limit", "nbins"}
    if unknown:
        raise ValueError(f"Unknown clahe arguments: {unknown!r}.")
    scope = args.get("scope")
    if scope not in ("plane", "volume"):
        raise ValueError("clahe requires scope='plane' or scope='volume'.")
    ndim = 2 if scope == "plane" else 3
    kernel_size = args.get("kernel_size")
    if isinstance(kernel_size, Integral):
        kernel_size = (kernel_size,) * ndim
    if (not isinstance(kernel_size, (list, tuple)) or len(kernel_size) != ndim
            or any(not isinstance(size, Integral) or isinstance(size, bool) or size < 1
                   for size in kernel_size)):
        raise ValueError("clahe kernel_size must give positive integer tile lengths in YX or ZYX order.")
    clip_limit = args.get("clip_limit", 0.01)
    if not isinstance(clip_limit, Real) or isinstance(clip_limit, bool) or not 0 <= clip_limit <= 1:
        raise ValueError("clahe clip_limit must be between 0 and 1.")
    nbins = args.get("nbins", 256)
    if not isinstance(nbins, Integral) or isinstance(nbins, bool) or not 2 <= nbins <= 16384:
        raise ValueError("clahe nbins must be an integer between 2 and 16384.")
    return dict(method="clahe", scope=scope, kernel_size=tuple(map(int, kernel_size)),
                clip_limit=float(clip_limit), nbins=int(nbins))


def clahe(image, scope, kernel_size, clip_limit, nbins):
    """Enhance local contrast with clipped, interpolated tile histograms.

    Parameters
    ----------
    image : numpy.ndarray
        YX or CYX plane, or ZCYX observation. Accept uint8 or uint16 counts
        and finite float16, float32 or float64 values in [0, 1].
        Use an explicit scaling step for signed counts.
    scope : {"plane", "volume"}
        Estimate YX histograms per plane or ZYX histograms throughout a
        single observation. Each channel is independent.
    kernel_size : int or tuple of int
        Required tile lengths in pixels, in YX or ZYX order. The
        configuration expands a scalar over all spatial axes.
    clip_limit : float
        Histogram clipping fraction in [0, 1], default 0.01 in the
        configuration. Zero disables clipping.
    nbins : int
        Number of histogram bins in [2, 16384], default 256 in the
        configuration.

    Returns
    -------
    numpy.ndarray
        Independent same-shape array in [0, 1], using float32 for float16
        and float32 inputs, or float64 for float64 and integer inputs.
        Constant regions follow scikit-image and return ones.

    Raises
    ------
    ValueError
        If a tile is larger than the spatial region, the layout is
        unsuitable or floating intensities are nonfinite or outside [0, 1].
    TypeError
        If the input dtype is unsupported.

    Notes
    -----
    Scikit-image quantizes intensities before equalization, reflects the
    image at the padding boundary, and rescales the equalized output.
    Small tiles can amplify noise and create spatial variations unrelated
    to fluorescence. Working arrays and tile histograms are allocated for
    one plane or channel volume at a time. Input intensities are unchanged.

    See Also
    --------
    skimage.exposure.equalize_adapthist
        Contrast-limited adaptive histogram equalization (Zuiderveld, 1994).

    Examples
    --------
    Use `{"method": "clahe", "scope": "plane", "kernel_size": (32, 32)}`
    for 32-by-32-pixel contextual tiles.
    """
    if scope == "plane" and image.ndim in (2, 3, 4):
        stack = image[(None,) * (4 - image.ndim)]
    elif scope == "volume" and image.ndim == 4:
        stack = image
    else:
        raise ValueError("clahe plane scope requires YX, CYX or ZCYX; volume scope requires ZCYX.")
    shape = stack.shape[-2:] if scope == "plane" else (stack.shape[0], *stack.shape[-2:])
    if any(size > length for size, length in zip(kernel_size, shape)):
        raise ValueError("clahe kernel_size must fit within the spatial region.")
    if image.dtype.type not in (np.uint8, np.uint16, np.float16, np.float32, np.float64):
        raise TypeError("clahe requires uint8, uint16 or floating intensities in [0, 1].")
    dtype = np.float32 if image.dtype.type in (np.float16, np.float32) else np.float64
    output = np.empty(stack.shape, dtype=dtype)

    for channel in range(stack.shape[1]):
        regions = stack[:, channel] if scope == "plane" else stack[:, channel][None]
        results = output[:, channel] if scope == "plane" else output[:, channel][None]
        for region, result in zip(regions, results):
            if image.dtype.kind == "f" and not (0 <= region.min() and region.max() <= 1):
                raise ValueError("clahe requires finite floating intensities in [0, 1].")
            if region.ndim == 3 and region.shape[-1] in (3, 4):
                # A length-one axis avoids scikit-image's RGB(A) shape heuristic.
                result[...] = equalize_adapthist(region[..., None], (*kernel_size, 1),
                                                 clip_limit, nbins)[..., 0]
            else:
                result[...] = equalize_adapthist(region, kernel_size, clip_limit, nbins)
    return output.reshape(image.shape)
