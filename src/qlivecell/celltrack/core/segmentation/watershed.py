import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed


def watershed2D(image, threshold, min_distance=3):
    """Split touching bright foreground on one prepared CYX plane.

    Parameters
    ----------
    image : numpy.ndarray
        One selected CYX channel, in prepared intensity units.
    threshold : float
        Strict foreground threshold in the image's intensity units.
    min_distance : int, optional
        Minimum peak separation in working-grid pixels. Defaults to 3.

    Returns
    -------
    numpy.ndarray
        YX int32 instance labels with zero as background.

    Notes
    -----
    Distance peaks serve as markers. Each foreground component with no
    peak gets a marker at its distance maximum. Foreground connectivity
    is face-sharing. The input is unchanged.
    """
    if image.shape[0] != 1:
        raise ValueError("watershed2D requires one prepared input channel.")
    return _distance_watershed(image[0], threshold, min_distance)


def _distance_watershed(image, threshold, min_distance):
    """Label thresholded foreground by flooding the negative EDT."""
    if not np.isfinite(threshold):
        raise ValueError("Watershed threshold must be finite.")
    if (isinstance(min_distance, (bool, np.bool_))
            or not isinstance(min_distance, (int, np.integer)) or min_distance < 1):
        raise ValueError("Watershed min_distance must be a positive integer.")
    foreground = image > threshold
    markers = np.zeros(image.shape, dtype=np.int32)
    if not foreground.any():
        return markers

    distances = ndi.distance_transform_edt(np.pad(foreground, 1))
    distances = distances[tuple(slice(1, -1) for _ in foreground.shape)].copy()
    peaks = peak_local_max(distances, min_distance=min_distance, labels=foreground, exclude_border=False)
    for label, index in enumerate(peaks, 1):
        markers[tuple(index)] = label

    components, n_components = ndi.label(foreground)
    seeded = set(components[markers != 0])
    missing = [label for label in range(1, n_components + 1) if label not in seeded]
    if missing:
        coordinates = ndi.maximum_position(distances, components, missing)
        for label, index in enumerate(coordinates, len(peaks) + 1):
            markers[index] = label
    return watershed(-distances, markers, mask=foreground)
