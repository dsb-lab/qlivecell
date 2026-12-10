from numbers import Integral, Real

import numpy as np
from skimage.restoration import denoise_tv_chambolle

from .illumination import _check_counts


def check_total_variation_args(args, make_isotropic):
    """Validate the strength and stopping settings of Chambolle denoising.

    Parameters
    ----------
    args : dict
        Total variation settings with an explicit scope and positive weight.
    make_isotropic : bool
        Whether legacy Z resampling precedes preprocessing.

    Returns
    -------
    dict
        Independent settings with the relative tolerance and iteration cap.

    Raises
    ------
    ValueError
        If settings are invalid or the volume would be on a legacy Z grid.
    """
    unknown = args.keys() - {"method", "scope", "weight", "eps", "max_num_iter"}
    if unknown:
        raise ValueError(f"Unknown total_variation arguments: {unknown!r}.")
    scope = args.get("scope")
    if scope not in ("plane", "volume"):
        raise ValueError("total_variation requires scope='plane' or 'volume'.")
    if scope == "volume" and make_isotropic:
        raise ValueError("Volume total variation cannot be combined with make_isotropic.")
    weight = args.get("weight")
    if (not isinstance(weight, Real) or isinstance(weight, (bool, np.bool_))
            or not np.isfinite(weight) or weight <= 0):
        raise ValueError("total_variation weight must be finite and positive.")
    eps = args.get("eps", 2.e-4)
    if not isinstance(eps, Real) or isinstance(eps, (bool, np.bool_)) or not 0 < eps < 1:
        raise ValueError("total_variation eps must be between zero and one.")
    max_num_iter = args.get("max_num_iter", 200)
    if (not isinstance(max_num_iter, Integral) or isinstance(max_num_iter, (bool, np.bool_))
            or max_num_iter < 1):
        raise ValueError("total_variation max_num_iter must be a positive integer.")
    return dict(method="total_variation", scope=scope, weight=float(weight), eps=float(eps),
                max_num_iter=int(max_num_iter))


def total_variation(image, scope, weight, eps, max_num_iter):
    """Denoise each fluorescence channel with discrete total variation.

    Parameters
    ----------
    image : numpy.ndarray
        A CYX plane or ZCYX observation of finite intensities.
    scope : {"plane", "volume"}
        Independent YX planes or full ZYX neighborhoods.
    weight : float
        Strength of the total variation penalty in input intensity units.
        A larger value favors flatter regions.
    eps : float
        Relative change threshold for the backend's stopping criterion.
    max_num_iter : int
        Maximum solver iterations.

    Returns
    -------
    numpy.ndarray
        Independent float64 image in the input intensity units. Signed
        values are retained.

    Notes
    -----
    The discrete isotropic gradient norm groups forward differences at
    each voxel. The differences are measured per native index step.
    Unequal physical spacings are unweighted. Reversing sample order
    can change the grouped discrete differences. Strong denoising
    can attenuate faint objects and create steps in gradual ramps.
    """
    if image.ndim not in (3, 4) or (scope == "volume" and image.ndim != 4):
        raise ValueError("Total variation requires CYX or ZCYX, with ZCYX for volume scope.")
    _check_counts(image)
    output = np.empty(image.shape, dtype=np.float64)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        if scope == "volume":
            for channel in range(image.shape[1]):
                output[:, channel] = denoise_tv_chambolle(
                    image[:, channel].astype(np.float64, copy=False), weight=weight, eps=eps,
                    max_num_iter=max_num_iter, channel_axis=None,
                )
        else:
            for index in np.ndindex(image.shape[:-2]):
                output[index] = denoise_tv_chambolle(
                    image[index].astype(np.float64, copy=False), weight=weight, eps=eps,
                    max_num_iter=max_num_iter, channel_axis=None,
                )
    return output
