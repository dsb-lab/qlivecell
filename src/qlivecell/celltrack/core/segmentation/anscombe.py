import numpy as np


def anscombe_transform(image):
    """Approximately stabilize variance for calibrated Poisson counts.

    Parameters
    ----------
    image : numpy.ndarray
        YX, CYX or ZCYX image of finite nonnegative intensities in
        Poisson count units. Accept Boolean, integer and floating
        dtypes through 64 bits. Integer inputs must be at most 2**53
        for exact conversion to float64.

    Returns
    -------
    numpy.ndarray
        Independent same-shape float64 image containing
        `2 * sqrt(image + 3/8)`. The output is no longer in count units.

    Raises
    ------
    TypeError
        If the input dtype is unsupported.
    ValueError
        If the image is empty, the values are negative or nonfinite, or
        integer counts cannot be converted exactly.

    Notes
    -----
    Every pixel is transformed independently. The input is unchanged
    and only one output buffer is allocated. The transform aims for
    unit variance at moderate to high Poisson rates and does not
    itself denoise. Electronic offset, gain or Gaussian read noise
    require separate calibration or a different variance transform.
    An algebraic inverse is biased after denoising, especially at
    low photon counts.

    References
    ----------
    Anscombe, F. J. (1948). The transformation of Poisson, binomial
    and negative-binomial data. Biometrika 35, 246–254.

    Examples
    --------
    With calibrated count data, use
    `{"method": "anscombe_transform", "scope": "plane"}`.
    """
    if image.dtype.kind not in "buif" or image.dtype.itemsize > 8:
        raise TypeError("Anscombe transformation requires Boolean, integer or float inputs through 64 bits.")
    if image.size == 0:
        raise ValueError("Anscombe transformation requires nonempty intensities.")
    minimum, maximum = image.min(), image.max()
    if not 0 <= minimum <= maximum or not np.isfinite(maximum):
        raise ValueError("Anscombe transformation requires finite nonnegative Poisson counts.")
    if image.dtype.kind in "ui" and int(maximum) > 2**53:
        raise ValueError("Anscombe transformation integer counts must be at most 2**53.")
    output = np.add(image, 0.375, dtype=np.float64)
    np.sqrt(output, out=output)
    output *= 2
    return output
