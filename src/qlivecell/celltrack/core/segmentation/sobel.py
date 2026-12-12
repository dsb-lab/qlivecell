import sys

import numpy as np
from skimage import filters, measure
from skimage.draw import polygon
from skimage.util import img_as_float32

import qlivecell.config as cfg
from ..tools.tools import printfancy


def _contour_area(contour):
    y, x = contour.T
    return abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2


def sobel_candidates(image, low_threshold, high_threshold, min_component_area):
    """Trace and fill Sobel edge components on the working image grid.

    Parameters
    ----------
    image : numpy.ndarray
        One prepared YX plane. Integer values are scaled by dtype via
        scikit-image img_as_float32. Floating intensities retain their units.
    low_threshold, high_threshold : float
        Ordered nonnegative thresholds for scikit-image Sobel magnitude.
        Weak pixels are retained when connected to a strong seed by hysteresis.
    min_component_area : int
        Minimum number of edge pixels in an 8-connected component.

    Returns
    -------
    list of tuple
        Component ID and filled row and column arrays for each candidate.
        Candidates can overlap.

    Notes
    -----
    Each edge component is padded before tracing at level 0.5. The outer
    contour is selected by shoelace area. Filling can remove interior holes.
    The input is unchanged. Gaussian smoothing and gain belong upstream.
    """
    if not 0 <= low_threshold <= high_threshold < np.inf:
        raise ValueError("Sobel thresholds must be finite, nonnegative and ordered.")
    if (isinstance(min_component_area, (bool, np.bool_))
            or not isinstance(min_component_area, (int, np.integer))
            or min_component_area < 1):
        raise ValueError("Sobel min_component_area must be a positive integer.")
    gradient = filters.sobel(img_as_float32(image))
    edges = filters.apply_hysteresis_threshold(gradient, low_threshold, high_threshold)
    candidates = []
    for region in measure.regionprops(measure.label(edges, connectivity=2)):
        if region.area < min_component_area:
            continue
        contours = measure.find_contours(np.pad(region.image, 1), 0.5)
        if not contours:
            continue
        contour = max(contours, key=_contour_area)
        if len(contour) >= 3:
            y, x = (contour + np.asarray(region.bbox[:2]) - 1).T
            rows, cols = polygon(y, x, shape=image.shape)
            candidates.append((region.label, rows, cols))
    return candidates


def _resolve_sobel_candidates(candidates, width):
    """Return original filled masks with exclusive ownership and a rejection count."""
    candidates = [(label, rows, cols) for label, rows, cols in candidates if len(rows)]
    pixels = []
    bounds = []
    for _, rows, cols in candidates:
        pixels.append(rows * width + cols)
        bounds.append((rows.min(), cols.min(), rows.max(), cols.max()))

    contained = set()
    partial = []
    for i, (first, _, _) in enumerate(candidates):
        y0, x0, y1, x1 = bounds[i]
        for j in range(i + 1, len(candidates)):
            v0, u0, v1, u1 = bounds[j]
            if y1 < v0 or v1 < y0 or x1 < u0 or u1 < x0:
                continue
            second = candidates[j][0]
            # Each polygon fill emits each pixel at most once.
            shared = np.intersect1d(pixels[i], pixels[j], assume_unique=True).size
            if shared == len(pixels[i]) == len(pixels[j]):
                contained.add(max(first, second))
            elif shared == len(pixels[i]):
                contained.add(first)
            elif shared == len(pixels[j]):
                contained.add(second)
            elif shared:
                partial.append((first, second))

    # Only partial overlaps between surviving candidates count as conflicts.
    rejected = set()
    for first, second in partial:
        if first not in contained and second not in contained:
            rejected.update((first, second))
    discarded = contained | rejected
    return [candidate for candidate in candidates if candidate[0] not in discarded], len(rejected)


def sobel2D(image, low_threshold=0.01, high_threshold=0.05, min_component_area=10):
    """Segment one prepared CYX plane by filling Sobel contours.

    Parameters
    ----------
    image : numpy.ndarray
        CYX plane with one channel, in the chosen gradient intensity units.
    low_threshold, high_threshold : float, optional
        Hysteresis thresholds for the Sobel gradient.
    min_component_area : int, optional
        Minimum edge-component area in working-grid pixels.

    Returns
    -------
    numpy.ndarray
        YX int32 instance labels. Zero is background.

    Notes
    -----
    Keep the lowest component ID for identical masks. Keep outer fills
    for nested masks, which can fill genuine holes. Reject both candidates
    in every partial overlap remaining after those rules. Retained
    geometries are unchanged. Report the number of rejected candidates
    per plane. Edge-component area and filled mask area are distinct.
    """
    if image.shape[0] != 1:
        raise ValueError("sobel2D requires one prepared input channel.")
    candidates = sobel_candidates(image[0], low_threshold, high_threshold, min_component_area)
    candidates, rejected = _resolve_sobel_candidates(candidates, image.shape[-1])
    if rejected:
        printfancy(f"Sobel2D rejected {rejected} candidate(s) with partial overlap.")
        if cfg.CLEARPRINTS and sys.stdout.isatty():
            # Keep the diagnostic above the rows cleared by progress updates.
            print("\n" * 4)
    labels = np.zeros(image.shape[-2:], dtype=np.int32)
    for label, rows, cols in candidates:
        labels[rows, cols] = label
    return labels
