from numbers import Real

import numpy as np

from .illumination import _check_counts


def check_channel_combination_args(args):
    """Validate a weighted combination of prepared input channels.

    Parameters
    ----------
    args : dict
        Unresolved settings using `channel_combination` parameters.

    Returns
    -------
    dict
        Independent settings with a float64 copy of the coefficient vector.

    Raises
    ------
    ValueError
        If the configuration or weights are invalid.
    """
    unknown = args.keys() - {"method", "scope", "weights"}
    if unknown:
        raise ValueError(f"Unknown channel_combination arguments: {unknown!r}.")
    if args.get("scope") != "plane":
        raise ValueError("channel_combination requires scope='plane'.")
    weights = np.asarray(args.get("weights"))
    if (weights.ndim != 1 or weights.size == 0 or weights.dtype.kind not in "iuf"
            or not np.isfinite(weights).all() or not np.any(weights)):
        raise ValueError("channel_combination weights must be a nonempty finite vector with a nonzero coefficient.")
    weights = weights.astype(np.float64)
    if not np.isfinite(weights).all():
        raise ValueError("channel_combination weights must be representable in float64.")
    return dict(method="channel_combination", scope="plane", weights=weights)


def channel_combination(image, weights):
    """Form one segmentation fluorescence image as a weighted channel sum.

    Parameters
    ----------
    image : numpy.ndarray
        CYX plane or ZCYX observation. Intensities must be finite.
        Integer counts must lie in [-2**53, 2**53].
    weights : numpy.ndarray
        One finite coefficient per prepared input channel, in current
        channel order. The coefficients are applied as supplied.
        All ones sum channels and weights of 1/C average them.

    Returns
    -------
    numpy.ndarray
        Independent float64 image of shape (1, Y, X) or (Z, 1, Y, X).
        Values can be signed. The intensity scale is defined by the
        weighted sum. Native spatial coordinates remain unchanged.

    Raises
    ------
    ValueError
        If the layout, intensity values or channel count are invalid.
    TypeError
        If the image dtype is unsupported.
    FloatingPointError
        If weighted arithmetic produces nonfinite values.

    Notes
    -----
    The operation changes only the temporary model channel axis.
    Native source, analysis and display channels remain intact.
    Incomparable input units or noise levels can make a sum
    misleading. No automatic channel averaging, normalization or
    clipping is performed. One combined result buffer is used.

    Examples
    --------
    Use `{"method": "channel_combination", "scope": "plane",
    "weights": [0.7, 0.3]}` to combine two selected model channels.
    """
    if image.ndim not in (3, 4) or image.shape[-3] != len(weights):
        raise ValueError("channel_combination requires one weight per prepared input channel.")
    _check_counts(image)
    result = np.einsum("...cyx,c->...yx", image, weights, dtype=np.float64)
    if not np.isfinite(result.min()) or not np.isfinite(result.max()):
        raise FloatingPointError("channel_combination produced nonfinite intensities.")
    return np.expand_dims(result, axis=-3)


def check_spectral_unmixing_args(args):
    """Validate a measured square spectral mixing matrix and invert it.

    Parameters
    ----------
    args : dict
        Unresolved settings using `spectral_unmixing` parameters.

    Returns
    -------
    dict
        Independent settings with the float64 inverse matrix.

    Raises
    ------
    ValueError
        If the configuration is invalid, the matrix is singular, or
        it exceeds the chosen maximum condition number.
    """
    unknown = args.keys() - {"method", "scope", "mixing_matrix", "max_condition"}
    if unknown:
        raise ValueError(f"Unknown spectral_unmixing arguments: {unknown!r}.")
    if args.get("scope") != "plane":
        raise ValueError("spectral_unmixing requires scope='plane'.")
    matrix = np.asarray(args.get("mixing_matrix"))
    if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 2
            or matrix.dtype.kind not in "iuf" or not np.isfinite(matrix).all() or matrix.min() < 0):
        raise ValueError("spectral_unmixing mixing_matrix must be finite, nonnegative and square, with at least two channels.")
    matrix = matrix.astype(np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("spectral_unmixing matrix values must be representable in float64.")
    maximum = args.get("max_condition")
    if not isinstance(maximum, Real) or isinstance(maximum, bool) or not np.isfinite(maximum) or maximum < 1:
        raise ValueError("spectral_unmixing max_condition must be finite and at least 1.")
    try:
        condition = np.linalg.cond(matrix)
        if not np.isfinite(condition) or condition > maximum:
            raise ValueError("spectral_unmixing matrix exceeds max_condition or is singular.")
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError as error:
        raise ValueError("spectral_unmixing could not invert the mixing matrix.") from error
    if not np.isfinite(inverse).all():
        raise ValueError("spectral_unmixing inverse must be representable in float64.")
    return dict(method="spectral_unmixing", scope="plane", inverse=inverse)


def spectral_unmixing(image, inverse):
    """Separate calibrated linear mixtures without imposing a positivity prior.

    Parameters
    ----------
    image : numpy.ndarray
        CYX plane or ZCYX observation of finite intensities after dark
        correction. Integer counts must lie in [-2**53, 2**53].
    inverse : numpy.ndarray
        Precomputed inverse of the configured square mixing matrix.
        For the forward matrix, rows index prepared detector channels
        and columns index source fluorophores in the desired order.

    Returns
    -------
    numpy.ndarray
        Independent same-shape float64 image with the estimated
        fluorophores in the calibration column order. Units follow
        the matrix calibration. The estimates can be negative.

    Raises
    ------
    TypeError
        If the input dtype is unsupported.
    ValueError
        If the prepared channel count, layout or intensities are invalid.
    FloatingPointError
        If the linear transform overflows.

    Notes
    -----
    The operation assumes a calibrated nonsingular square forward
    model with matched detector settings and co-registered inputs.
    It does not estimate spectra, correct nonlinear detector
    response or infer missing components. Similar reference spectra
    can amplify noise. Negative estimates are retained. The source
    is unchanged, and the pixel calculation allocates one model
    image using the precomputed inverse.

    See Also
    --------
    numpy.linalg.cond : Two-norm condition number of the matrix.
    numpy.linalg.inv : Inverse computed once during configuration.

    Examples
    --------
    Use `{"method": "spectral_unmixing", "scope": "plane",
    "mixing_matrix": [[1, 0.2], [0.1, 1]], "max_condition": 10}`
    if those coefficients are independently calibrated.
    """
    if image.ndim not in (3, 4) or image.shape[-3] != inverse.shape[1]:
        raise ValueError("spectral_unmixing matrix must match the prepared channel count.")
    _check_counts(image)
    result = np.einsum("...cyx,fc->...fyx", image, inverse, dtype=np.float64)
    if not np.isfinite(result.min()) or not np.isfinite(result.max()):
        raise FloatingPointError("spectral_unmixing produced nonfinite intensities.")
    return result
