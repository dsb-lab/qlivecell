from numbers import Integral, Real

import numpy as np

from .illumination import _check_counts


def check_photobleaching_args(args, total_times):
    """Validate a measured photobleaching retention profile.

    Parameters
    ----------
    args : dict
        Unresolved settings using `photobleaching_correction` parameters.
    total_times : int or None
        Expected number of dense source observations when known.

    Returns
    -------
    dict
        Independent settings with a float64 retention array.

    Raises
    ------
    ValueError
        If the configuration or retention profile is invalid.
    """
    unknown = args.keys() - {"method", "scope", "retention", "min_retention"}
    if unknown:
        raise ValueError(f"Unknown photobleaching_correction arguments: {unknown!r}.")
    if args.get("scope") != "plane":
        raise ValueError("photobleaching_correction requires scope='plane'.")
    retention = args.get("retention")
    if not isinstance(retention, np.ndarray) or retention.ndim != 2:
        raise ValueError("photobleaching_correction requires a TC retention array.")
    _check_counts(retention)
    if total_times is not None and retention.shape[0] != total_times:
        raise ValueError("Photobleaching retention must contain one entry per source observation.")
    minimum = args.get("min_retention")
    if not isinstance(minimum, Real) or isinstance(minimum, bool) or not 0 < minimum <= 1:
        raise ValueError("photobleaching_correction min_retention must be in (0, 1].")
    if retention.min() < minimum or retention.max() > 1:
        raise ValueError("Photobleaching retention values must be between min_retention and 1.")
    return dict(method="photobleaching_correction", scope="plane", retention=retention.astype(np.float64))


def photobleaching_correction(image, retention, time_index):
    """Apply externally measured, frame-aligned photobleaching compensation.

    Parameters
    ----------
    image : numpy.ndarray
        CYX plane or ZCYX observation of finite intensities after any
        necessary dark-offset correction.
    retention : numpy.ndarray
        Validated TC array of dimensionless fractions in (0, 1].
        Columns follow the prepared segmentation channel order.
        Provide an external model or measured fluorescence control.
    time_index : int
        Zero-based dense source observation index. For a dataset
        with a nonzero starting filename index, use its dense index.

    Returns
    -------
    numpy.ndarray
        Same-shaped independent float64 image containing the input
        divided by the specified retention fraction in each channel.
        The result retains input units and can be signed.

    Raises
    ------
    ValueError
        If the time or channel configuration does not match the data.
    TypeError
        If the input dtype is unsupported.
    FloatingPointError
        If the correction overflows.

    Notes
    -----
    The operation applies a single factor per channel and frame.
    It does not estimate bleaching from sample brightness or remove
    real temporal changes. Late noisy images remain noisy after
    compensation. The input is unchanged and one output buffer
    is allocated. Entire movie pixels are never needed by this step.

    Examples
    --------
    Use `{"method": "photobleaching_correction", "scope": "plane",
    "retention": retention_tc, "min_retention": 0.3}` with one row per
    source observation in its acquisition order.
    """
    if (not isinstance(time_index, Integral) or isinstance(time_index, bool)
            or not 0 <= time_index < len(retention)):
        raise ValueError("Photobleaching correction requires a matching dense source time_index.")
    if image.ndim not in (3, 4) or image.shape[-3] != retention.shape[1]:
        raise ValueError("Photobleaching retention channels must match the prepared image.")
    _check_counts(image)
    with np.errstate(over="raise", invalid="raise"):
        return np.divide(image, retention[time_index, :, None, None], dtype=np.float64)
