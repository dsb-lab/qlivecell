"""Refine explicitly paired binary masks on their native spatial grid."""

from numbers import Integral, Real

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries


def _mask_pair_region(target_mask, reference_mask):
    """Bound both nonempty supports with one in-image pixel on available sides.

    The caller supplies at least one foreground pixel. The margin preserves
    interior distances and inner boundaries without introducing exterior
    background at the true image edge.
    """
    region = []
    for axis, extent in enumerate(target_mask.shape):
        occupied = np.flatnonzero(
            target_mask.any(axis=1 - axis) | reference_mask.any(axis=1 - axis)
        )
        region.append(slice(max(0, occupied[0] - 1), min(extent, occupied[-1] + 2)))
    return tuple(region)


def contract_mask_to_reference(target_mask, reference_mask, *, max_erosion_px,
                               boundary_tolerance_px):
    """Select the target contraction with highest reference boundary recall.

    Parameters
    ----------
    target_mask, reference_mask : numpy.ndarray
        Two Boolean arrays on the same aligned native YX grid. True marks
        foreground. Strided and read-only arrays are supported. The caller
        establishes pairing and alignment.
    max_erosion_px : int
        Nonnegative integer radius in pixels. Test every integer from zero
        through this radius, inclusive.
    boundary_tolerance_px : float
        Finite, nonnegative Euclidean distance in pixels. A reference
        boundary pixel counts as recalled at or below this distance from
        the candidate boundary.

    Returns
    -------
    contracted_mask : numpy.ndarray
        New YX Boolean array containing a subset of the target pixels.
    report : dict
        `radii_px` and `boundary_recall` are one-dimensional arrays of
        trial radii and scores. `selected_radius_px` and `selected_score`
        describe the first maximum. `target_size`, `reference_size`,
        `contracted_size` and `removed_size` count pixels. Zero sizes denote
        empty masks. `target_boundary_empty`, `reference_boundary_empty`
        and `contracted_boundary_empty` describe the three inner boundaries.
        `target_components` and `contracted_components` count 8-connected
        foreground components. `maximum_at_limit` includes ties with the
        largest radius, and `all_scores_zero` flags a zero maximum.

    Raises
    ------
    TypeError
        If a mask is not an unmasked Boolean NumPy array, or either
        parameter has the wrong type. Booleans are not distances.
    ValueError
        If the shapes or dimensionalities differ from the input contract,
        the radius is outside the representable range, or the tolerance is
        negative or nonfinite.

    Notes
    -----
    A candidate retains pixels with SciPy interior Euclidean distance
    strictly greater than its radius. Radius zero preserves the target.
    Inner boundaries use scikit-image face connectivity, with no exterior
    padding. If either boundary is empty, the score is zero. Ties choose
    the smallest radius, so all-zero curves keep the original target.
    Zero-sized grids return empty masks and all-zero curves.

    Distances and boundaries are computed on the joint bounding box with
    a real in-image margin. Widely separated components can require the
    whole grid. Inputs remain unchanged. The output occupies the native
    grid, with temporary distance and label arrays limited to the crop.

    The directional score counts reference boundary pixels only. Additional
    target boundaries incur no direct penalty, but uniform erosion can
    remove thin protrusions. All report fields are diagnostics.

    Examples
    --------
    >>> target = np.zeros((9, 9), dtype=bool)
    >>> target[2:7, 2:7] = True
    >>> reference = np.zeros_like(target)
    >>> reference[3:6, 3:6] = True
    >>> mask, report = contract_mask_to_reference(
    ...     target, reference, max_erosion_px=3, boundary_tolerance_px=0,
    ... )
    >>> report["selected_radius_px"]
    1
    """
    for mask in (target_mask, reference_mask):
        if (not isinstance(mask, np.ndarray) or np.ma.isMaskedArray(mask)
                or mask.dtype != np.bool_):
            raise TypeError("Target and reference must be unmasked Boolean NumPy arrays.")
    if target_mask.ndim != 2 or target_mask.shape != reference_mask.shape:
        raise ValueError("Target and reference must share the same two-dimensional YX shape.")
    if isinstance(max_erosion_px, (bool, np.bool_)) or not isinstance(max_erosion_px, Integral):
        raise TypeError("max_erosion_px must be an integer.")
    max_erosion_px = int(max_erosion_px)
    if not 0 <= max_erosion_px < np.iinfo(np.intp).max:
        raise ValueError("max_erosion_px must be nonnegative and fit the trial array.")
    if isinstance(boundary_tolerance_px, (bool, np.bool_)) or not isinstance(boundary_tolerance_px, Real):
        raise TypeError("boundary_tolerance_px must be a real number.")
    if not 0 <= boundary_tolerance_px < np.inf:
        raise ValueError("boundary_tolerance_px must be finite and nonnegative.")

    target_mask = np.asarray(target_mask)
    reference_mask = np.asarray(reference_mask)
    target_size = int(np.count_nonzero(target_mask))
    reference_size = int(np.count_nonzero(reference_mask))
    contracted = target_mask.copy()
    contracted_size = target_size
    radii = np.arange(max_erosion_px + 1, dtype=np.intp)
    scores = np.zeros(radii.size, dtype=np.float64)
    selected_radius = 0
    target_boundary_empty = reference_boundary_empty = True
    target_components = contracted_components = 0
    if target_size or reference_size:
        region = _mask_pair_region(target_mask, reference_mask)
        target = target_mask[region]
        reference = reference_mask[region]
        target_boundary = find_boundaries(target, mode="inner", connectivity=1)
        reference_boundary = find_boundaries(reference, mode="inner", connectivity=1)
        target_boundary_empty = not target_boundary.any()
        reference_boundary_empty = not reference_boundary.any()

        if target_size and not reference_boundary_empty:
            depth = ndi.distance_transform_edt(target)
            deepest = depth.max()
            for radius in radii:
                if radius >= deepest:
                    break
                boundary = (target_boundary if radius == 0 else
                            find_boundaries(depth > radius, mode="inner", connectivity=1))
                if boundary.any():
                    distances = ndi.distance_transform_edt(~boundary)
                    scores[radius] = (distances[reference_boundary] <= boundary_tolerance_px).mean()
            selected_radius = int(np.argmax(scores))

        # Legacy disconnected-part counts use diagonal adjacency.
        connectivity = np.ones((3, 3), dtype=bool)
        target_components = contracted_components = ndi.label(target, structure=connectivity)[1]
        if selected_radius:
            selected = depth > selected_radius
            contracted[region] = selected
            contracted_size = int(np.count_nonzero(selected))
            contracted_components = ndi.label(selected, structure=connectivity)[1]

    report = {
        "radii_px": radii,
        "boundary_recall": scores,
        "selected_radius_px": selected_radius,
        "selected_score": float(scores[selected_radius]),
        "target_size": target_size,
        "reference_size": reference_size,
        "contracted_size": contracted_size,
        "removed_size": target_size - contracted_size,
        "maximum_at_limit": bool(scores[-1] == scores[selected_radius]),
        "all_scores_zero": bool(scores[selected_radius] == 0.),
        "target_boundary_empty": target_boundary_empty,
        "reference_boundary_empty": reference_boundary_empty,
        "contracted_boundary_empty": selected_radius == 0 and target_boundary_empty,
        "target_components": target_components,
        "contracted_components": contracted_components,
    }
    return contracted, report
