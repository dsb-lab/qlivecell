import numpy as np

from .minmax import _apply_minmax, _minmax_bounds


def zscore_normalizer(image, scope):
    """Standardize fluorescence intensities using population moments.

    Parameters
    ----------
    image : numpy.ndarray
        Selected CYX plane or ZCYX observation. Plane scope also accepts
        YX. Supported dtypes are Boolean, integers through 64 bits and
        float16, float32 and float64.
    scope : {"plane", "volume"}
        Reduce over YX independently for each plane and channel, or over
        ZYX for each channel of one ZCYX observation. No calibration is
        needed.

    Returns
    -------
    numpy.ndarray
        Independent same-shape array containing (image - mean) / std
        with population std (ddof=0). Constant regions map to zero.
        Boolean, through-16-bit integers and float16/32 give float32.
        Float64 and 32- or 64-bit integers give float64.

    Raises
    ------
    ValueError
        If the layout does not match the scope, the spatial reduction is
        empty or the input contains NaN or infinity.
    TypeError
        If the dtype is unsupported.

    Notes
    -----
    Input values are left intact. Moment accumulation uses float64
    statistics and plane-sized temporaries. Internally translating and
    scaling to bounded values avoids overflow and cancellation, and the
    affine change cancels in standardization. The output is signed and
    unclipped. Outliers affect both moments. Standardized intensities
    are temporary model inputs and have no native intensity units.
    """
    if scope == "plane" and image.ndim in (2, 3, 4):
        stack = image[(None,) * (4 - image.ndim)]
    elif scope == "volume" and image.ndim == 4:
        stack = image
    else:
        raise ValueError("Z-score plane scope requires YX, CYX or ZCYX; volume scope requires ZCYX.")

    output = np.empty(stack.shape, dtype=np.result_type(np.float32, image.dtype))
    for channel in range(stack.shape[1]):
        if scope == "volume":
            stats = _zscore_channel_stats(stack[:, channel])
        for z, plane in enumerate(stack[:, channel]):
            if scope == "plane":
                stats = _zscore_channel_stats(plane[None])
            output[z, channel] = _apply_zscore(plane, stats)
    return output.reshape(image.shape)


def _zscore_channel_stats(planes):
    """Return one channel's native bounds and bounded-coordinate moments.

    Parameters
    ----------
    planes : numpy.ndarray
        ZYX view of a single channel, with no time axis.

    Returns
    -------
    tuple
        Native minimum, native maximum, mean and population standard
        deviation. The moments refer to the bounded coordinate system
        defined by the two extrema.

    Notes
    -----
    The extrema reduction validates all planes. Bounded coordinates
    preserve small differences at large integer offsets and permit
    computing variance even where the native variance is unrepresentable.
    """
    minimum, maximum = _minmax_bounds(planes, None)
    minimum, maximum = minimum.ravel()[0], maximum.ravel()[0]
    mean, std = _zscore_moments(planes, minimum, maximum)
    return minimum, maximum, mean, std


def _zscore_moments(chunks, minimum, maximum):
    """Merge float64 population moments of bounded chunks.

    Parameters
    ----------
    chunks : iterable of numpy.ndarray
        Nonempty spatial blocks of a single channel. Chunk sizes may vary.
    minimum, maximum : numpy scalar
        Native extrema shared across all chunks.

    Returns
    -------
    mean, std : float
        Mean and population standard deviation in bounded coordinates.

    Notes
    -----
    Combine each block's centered sum of squares with the previous
    population using the Chan, Golub and LeVeque update. Only one
    transformed block and its variance workspace are needed at once.
    """
    if minimum == maximum:
        return 0.0, 0.0
    count, mean, m2 = 0, 0.0, 0.0
    for chunk in chunks:
        values = _apply_minmax(chunk, minimum, maximum)
        n = values.size
        block_mean = np.mean(values, dtype=np.float64)
        block_m2 = n * np.var(values, dtype=np.float64)
        delta = block_mean - mean
        total = count + n
        m2 += block_m2 + delta**2 * count * n / total
        mean += delta * n / total
        count = total
    return mean, np.sqrt(m2 / count)


def _apply_zscore(image, stats):
    """Apply shared channel statistics to a plane without modifying it.

    Parameters
    ----------
    image : numpy.ndarray
        YX plane.
    stats : tuple
        Native extrema and bounded-coordinate moments from
        `_zscore_channel_stats`.

    Returns
    -------
    numpy.ndarray
        Normalized plane in the output dtype of `zscore_normalizer`.
    """
    minimum, maximum, mean, std = stats
    output = _apply_minmax(image, minimum, maximum)
    if std != 0:
        np.subtract(output, mean, out=output, dtype=np.float64)
        np.divide(output, std, out=output, dtype=np.float64)
    return output
