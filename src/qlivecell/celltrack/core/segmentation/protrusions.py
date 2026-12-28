"""Geometry-based protrusion candidates on native Boolean masks."""

from numbers import Real

import numpy as np
from scipy import ndimage as ndi

from .local_thickness import compute_local_thickness


def detect_protrusions(original_mask, reference_mask, *, spacing, max_radius,
                       min_body_distance):
    """Select thin original foreground at a specified reference clearance.

    Parameters
    ----------
    original_mask, reference_mask : numpy.ndarray
        Unmasked Boolean masks with the same aligned native YX or ZYX shape.
        True denotes original instance foreground or reference foreground.
        The caller establishes the pairing and alignment.
    spacing : tuple, list or numpy.ndarray
        One finite, positive spacing per native axis in YX or ZYX order.
        Both thresholds use the same units as spacing, for example micrometres.
    max_radius : float
        Finite, nonnegative ceiling on the exact local thickness radius.
        A foreground site qualifies when its radius is finite and strictly
        below this value. A zero ceiling yields an empty candidate mask.
    min_body_distance : float or None
        None disables screening by the reference. Zero selects exterior
        foreground with no further clearance. A positive value selects
        exterior foreground at or above the calibrated Euclidean distance
        to the nearest reference foreground center. The reference must
        contain foreground whenever screening is active.

    Returns
    -------
    candidates : numpy.ndarray
        Independent native-shape Boolean mask contained in the original mask.
        Sites with undefined local thickness are excluded.
    report : dict
        The supplied `spacing`, `max_radius` and `min_body_distance`, counts
        `original_size` and `reference_size`, `undefined_thickness_count`,
        `thickness_qualified_size` before reference screening, and final
        `candidate_size`. The report holds scalar counts and settings.

    Raises
    ------
    TypeError
        If either mask, spacing or a threshold has an invalid type.
        Boolean numbers are rejected.
    ValueError
        If the shapes, calibration or thresholds are invalid, or the
        reference is empty while distance screening is active.

    Notes
    -----
    Exact local radii use acquired background and open digital balls via
    `compute_local_thickness`. The thickness array is released before
    clearance computation. Positive clearance needs only a crop containing
    the remaining thin exterior foreground and every reference site. The
    distance transform uses calibrated voxel centers, including on an
    anisotropic ZYX grid. The input masks stay unchanged. These geometric
    candidates can include artifacts with similar thickness and clearance.

    Examples
    --------
    >>> original = np.zeros((3, 5), dtype=bool)
    >>> original[1, 1:4] = True
    >>> reference = np.zeros_like(original)
    >>> reference[1, 1] = True
    >>> mask, report = detect_protrusions(
    ...     original, reference, spacing=(1., 1.), max_radius=1.5,
    ...     min_body_distance=2.,
    ... )
    >>> report["candidate_size"]
    1
    """
    for mask in (original_mask, reference_mask):
        if (not isinstance(mask, np.ndarray) or np.ma.isMaskedArray(mask)
                or mask.dtype != np.bool_):
            raise TypeError("Original and reference must be unmasked Boolean NumPy arrays.")
    if original_mask.ndim not in (2, 3) or original_mask.shape != reference_mask.shape:
        raise ValueError("Original and reference must have the same native YX or ZYX shape.")

    limits = []
    for name, value in (("max_radius", max_radius), ("min_body_distance", min_body_distance)):
        if name == "min_body_distance" and value is None:
            limits.append(None)
            continue
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number.")
        try:
            value = float(value)
        except OverflowError as error:
            raise ValueError(f"{name} must be finite and nonnegative.") from error
        if not 0 <= value < np.inf:
            raise ValueError(f"{name} must be finite and nonnegative.")
        limits.append(value)
    max_radius, min_body_distance = limits

    original_mask = np.asarray(original_mask)
    reference_mask = np.asarray(reference_mask)
    reference_size = np.count_nonzero(reference_mask)
    if min_body_distance is not None and not reference_size:
        raise ValueError("reference_mask must contain foreground when distance screening is active.")

    thickness = compute_local_thickness(original_mask, spacing=spacing)
    spacing = tuple(float(step) for step in spacing)
    candidates = np.isfinite(thickness)
    undefined = candidates.size - np.count_nonzero(candidates)
    np.less(thickness, max_radius, out=candidates, where=candidates)
    candidates &= original_mask
    del thickness
    thickness_qualified_size = np.count_nonzero(candidates)

    if min_body_distance is not None:
        candidates[reference_mask] = False
        if min_body_distance > 0 and candidates.any():
            region = []
            for axis in range(candidates.ndim):
                other_axes = tuple(i for i in range(candidates.ndim) if i != axis)
                occupied = np.flatnonzero(candidates.any(axis=other_axes)
                                          | reference_mask.any(axis=other_axes))
                region.append(slice(occupied[0], occupied[-1] + 1))
            region = tuple(region)

            # Thickness has already validated distances on the native grid.
            active_axes = np.asarray(candidates.shape) > 1
            sampling = np.ones(candidates.ndim, dtype=np.float64)
            native_spacing = np.asarray(spacing)[active_axes]
            _, exponent = np.frexp(native_spacing.max())
            sampling[active_axes] = np.ldexp(native_spacing, -exponent)
            distance = ndi.distance_transform_edt(~reference_mask[region], sampling=sampling)
            np.ldexp(distance, exponent, out=distance)
            selected = candidates[region]
            np.greater_equal(distance, min_body_distance, out=selected, where=selected)

    report = {
        "spacing": spacing,
        "max_radius": max_radius,
        "min_body_distance": min_body_distance,
        "original_size": np.count_nonzero(original_mask),
        "reference_size": reference_size,
        "undefined_thickness_count": undefined,
        "thickness_qualified_size": thickness_qualified_size,
        "candidate_size": np.count_nonzero(candidates),
    }
    return candidates, report
