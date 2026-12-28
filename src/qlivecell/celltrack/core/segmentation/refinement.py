"""Refine explicitly paired binary masks on their native spatial grid."""

from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.segmentation import find_boundaries

from .combination import _reciprocal_partner
from .overlap import compute_instance_overlaps
from .protrusions import detect_protrusions, recover_protrusions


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


def _check_contraction_args(max_erosion_px, boundary_tolerance_px):
    """Validate shared sweep parameters even when there are no matched masks."""
    if isinstance(max_erosion_px, (bool, np.bool_)) or not isinstance(max_erosion_px, Integral):
        raise TypeError("max_erosion_px must be an integer.")
    max_erosion_px = int(max_erosion_px)
    if not 0 <= max_erosion_px < np.iinfo(np.intp).max:
        raise ValueError("max_erosion_px must be nonnegative and fit the trial array.")
    if isinstance(boundary_tolerance_px, (bool, np.bool_)) or not isinstance(boundary_tolerance_px, Real):
        raise TypeError("boundary_tolerance_px must be a real number.")
    if not 0 <= boundary_tolerance_px < np.inf:
        raise ValueError("boundary_tolerance_px must be finite and nonnegative.")
    return max_erosion_px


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
    max_erosion_px = _check_contraction_args(max_erosion_px, boundary_tolerance_px)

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


def _volume_contraction_parameters(shape, voxel_spacing_um, max_erosion_um, boundary_tolerance_um):
    """Validate physical inputs for float64 EDT and face-center calculations."""
    if (not isinstance(voxel_spacing_um, (tuple, list, np.ndarray))
            or np.ma.isMaskedArray(voxel_spacing_um)):
        raise TypeError("voxel_spacing_um must be a sequence of real numbers.")
    if ((isinstance(voxel_spacing_um, np.ndarray) and voxel_spacing_um.ndim != 1)
            or len(voxel_spacing_um) != 3):
        raise ValueError("voxel_spacing_um must contain three spacings in ZYX order.")

    names = ("voxel_spacing_um",) * 3 + ("max_erosion_um", "boundary_tolerance_um")
    values = []
    for name, value in zip(names, (*voxel_spacing_um, max_erosion_um, boundary_tolerance_um)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(f"{name} must contain real numbers.")
        try:
            value = float(value)
        except OverflowError as error:
            raise ValueError(f"{name} must be finite.") from error
        if not 0 <= value < np.inf:
            raise ValueError(f"{name} must be finite and nonnegative.")
        values.append(value)

    spacing = np.array(values[:3], dtype=np.float64)
    if np.any(spacing == 0):
        raise ValueError("voxel_spacing_um must be strictly positive.")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        extent = np.maximum(1, shape) * spacing
        radius_squared = extent @ extent
        half_step_squared = (spacing.min() / 2.)**2
        areas = np.array([spacing[1] * spacing[2], spacing[0] * spacing[2], spacing[0] * spacing[1]])
        # Across each axis there is at most one face per acquired voxel pair.
        voxels = np.prod(shape, dtype=np.intp)
        face_area_bound = (voxels - voxels // np.maximum(1, shape)) @ areas
    # Keep half-steps out of squared-distance underflow and leave headroom
    # for the spatial tree's distance calculations and cutoff guard.
    if (half_step_squared < np.finfo(float).tiny or radius_squared > np.finfo(float).max / 4
            or not np.isfinite(face_area_bound)):
        raise ValueError("voxel_spacing_um and the grid shape exceed float64 distance or area range.")
    return spacing, values[3], values[4], np.sqrt(radius_squared), areas


def _volume_pair_region(target, reference):
    """Bound both nonempty supports with a one-voxel in-grid margin."""
    region = []
    for axis, extent in enumerate(target.shape):
        other_axes = tuple(i for i in range(3) if i != axis)
        occupied = np.flatnonzero(target.any(axis=other_axes) | reference.any(axis=other_axes))
        region.append(slice(max(0, occupied[0] - 1), min(extent, occupied[-1] + 2)))
    return tuple(region)


def _exposed_volume_faces(mask):
    """Place observable face centers on the doubled integer ZYX lattice."""
    centers = []
    for axis in range(3):
        lower = [slice(None)] * 3
        upper = lower.copy()
        lower[axis] = slice(None, -1)
        upper[axis] = slice(1, None)
        left = mask[tuple(lower)]
        right = mask[tuple(upper)]
        for exposed in (right & ~left, left & ~right):
            faces = 2 * np.argwhere(exposed)
            # Opposing faces have the same midpoint between the two slices.
            faces[:, axis] += 1
            centers.append(faces)
    return np.concatenate(centers)


def _nearest_volume_faces(reference_faces, reference_coords, candidate_faces, half_spacing,
                          tolerance, search_radius):
    """Find inclusive hits with exact lattice rechecks at the physical cutoff."""
    tree = cKDTree(candidate_faces * half_spacing)
    distances, indices = tree.query(reference_coords, distance_upper_bound=search_radius)
    rows = np.flatnonzero(np.isfinite(distances))
    delta = (reference_faces[rows] - candidate_faces[indices[rows]]) * half_spacing
    within = np.sqrt((delta * delta).sum(axis=1)) <= tolerance
    hits = np.zeros(len(reference_faces), dtype=bool)
    hits[rows[within]] = True

    # Translated float coordinates can change the order of nearly tied
    # neighbors. Check the guarded ball only when the nearest query misses
    # after recomputing its distance in relative lattice coordinates.
    for index in rows[~within]:
        neighbors = tree.query_ball_point(reference_coords[index], search_radius)
        delta = (reference_faces[index] - candidate_faces[neighbors]) * half_spacing
        hits[index] = (np.sqrt((delta * delta).sum(axis=1)) <= tolerance).any()
    return hits


def contract_volume_to_reference(target_mask, reference_mask, *, voxel_spacing_um,
                                 max_erosion_um, boundary_tolerance_um):
    """Select the native 3D contraction with highest reference face recall.

    Parameters
    ----------
    target_mask, reference_mask : numpy.ndarray
        Unmasked Boolean arrays on the same aligned native ZYX grid. True
        marks foreground. Read-only and strided arrays are supported and
        remain unchanged. The caller establishes pairing and alignment.
    voxel_spacing_um : tuple, list or numpy.ndarray
        Three finite, strictly positive voxel spacings in Z, Y, X order,
        in micrometres. Supply native spacings, including for a single plane.
    max_erosion_um : float
        Finite, nonnegative maximum erosion radius in micrometres, inclusive.
    boundary_tolerance_um : float
        Finite, nonnegative Euclidean distance in micrometres. A reference
        face counts when its center is at or within this distance of a
        candidate face center, irrespective of the candidate's orientation.

    Returns
    -------
    contracted_mask : numpy.ndarray
        Independent native ZYX Boolean array containing a subset of the target.
    report : dict
        `voxel_spacing_um`, `max_erosion_um` and `boundary_tolerance_um`
        record the physical inputs. `radii_um` and `boundary_recall` form
        a complete right-continuous curve including the actual cap.
        `selected_radius_um` and `selected_score` describe the first
        maximum. `distinct_geometries` counts states including the original
        and any reachable empty mask, counting an off-transition cap only
        once with its preceding state. `global_optimum_guaranteed` and
        `score_curve_complete` are true.
        `target_size`, `reference_size`, `contracted_size` and
        `removed_size` count voxels. `target_components` and
        `contracted_components` use 26-connected foreground.
        `target_boundary_empty`, `reference_boundary_empty` and
        `contracted_boundary_empty` flag masks with no observable faces.
        `target_fills_volume` flags a target covering a nonempty native grid.
        `all_scores_zero` flags a zero maximum and `maximum_at_limit`
        includes ties at the actual cap.

    Raises
    ------
    TypeError
        If either mask or a numerical argument has an invalid type.
        Boolean numbers are rejected.
    ValueError
        If masks do not share a ZYX shape, the spacing or distances are
        invalid, or the physical grid exceeds the usable float64 range.

    Notes
    -----
    A positive radius retains target centers with a calibrated SciPy
    Euclidean distance to acquired background centers strictly greater than
    that radius. Radius zero retains the target. Each distinct reachable
    float64 depth is tested, even after perfect recall. An off-transition
    cap reuses the preceding score. Ties choose the smallest radius.

    The directional score weights observable reference faces by their
    physical areas. Faces separate acquired foreground and background
    across the six axis neighbors. The exterior of the acquisition is
    omitted. An empty surface scores zero. Empty or field-filling targets
    remain unchanged, as do targets whose whole score curve is zero.

    The joint bounding box with one actual in-grid margin voxel preserves
    the full-grid result. The calculations do not interpolate or resample
    masks. Temporary distance and face arrays are limited to that crop.
    Time depends on crop size, surface complexity and the number of depth
    transitions. Uniform erosion can remove thin structures or disconnect
    components. The numerical optimum describes surface agreement and
    does not establish biological accuracy.

    Examples
    --------
    >>> target = np.zeros((7, 7, 7), dtype=bool)
    >>> target[1:6, 1:6, 1:6] = True
    >>> reference = np.zeros_like(target)
    >>> reference[2:5, 2:5, 2:5] = True
    >>> mask, report = contract_volume_to_reference(
    ...     target, reference, voxel_spacing_um=(0.5, 0.5, 0.5),
    ...     max_erosion_um=1.2, boundary_tolerance_um=0,
    ... )
    >>> report["selected_radius_um"]
    0.5
    """
    for mask in (target_mask, reference_mask):
        if (not isinstance(mask, np.ndarray) or np.ma.isMaskedArray(mask)
                or mask.dtype != np.bool_):
            raise TypeError("Target and reference must be unmasked Boolean NumPy arrays.")
    if target_mask.ndim != 3 or target_mask.shape != reference_mask.shape:
        raise ValueError("Target and reference must share the same three-dimensional ZYX shape.")
    spacing, maximum, tolerance, diagonal, areas = _volume_contraction_parameters(
        target_mask.shape, voxel_spacing_um, max_erosion_um, boundary_tolerance_um,
    )

    target_mask = np.asarray(target_mask)
    reference_mask = np.asarray(reference_mask)
    target_size = int(np.count_nonzero(target_mask))
    reference_size = int(np.count_nonzero(reference_mask))
    target_fills_volume = bool(target_size and target_size == target_mask.size)
    target_boundary_empty = not target_size or target_fills_volume
    reference_boundary_empty = not reference_size or reference_size == reference_mask.size

    radii = np.array([0.])
    scores = np.zeros(1)
    selected = 0
    target_components = contracted_components = 0
    if target_fills_volume:
        target_components = contracted_components = 1
    elif target_size:
        region = _volume_pair_region(target_mask, reference_mask)
        target = target_mask[region]
        connectivity = np.ones((3, 3, 3), dtype=bool)
        target_components = contracted_components = ndi.label(target, structure=connectivity)[1]
        depth = ndi.distance_transform_edt(target, sampling=spacing)
        events = np.unique(depth[(0 < depth) & (depth <= maximum)])
        radii = np.concatenate((radii, events))
        scores = np.zeros(radii.size)
        if not reference_boundary_empty:
            reference_faces = _exposed_volume_faces(reference_mask[region])
            ref_axes = np.nonzero(reference_faces % 2)[1]
            ref_area = np.bincount(ref_axes, minlength=3) @ areas
            half_spacing = spacing / 2
            reference_coords = reference_faces * half_spacing
            # The cap on tree queries handles arbitrarily large finite
            # tolerances without changing the final physical test.
            search_radius = min(tolerance, diagonal) + 32 * np.finfo(float).eps * diagonal
            deepest = depth.max()
            for index, radius in enumerate(radii):
                if radius >= deepest:
                    break
                candidate = target if index == 0 else depth > radius
                faces = _exposed_volume_faces(candidate)
                hits = _nearest_volume_faces(
                    reference_faces, reference_coords, faces, half_spacing, tolerance, search_radius,
                )
                scores[index] = np.bincount(ref_axes[hits], minlength=3) @ areas / ref_area
            selected = int(np.argmax(scores))

    contracted = target_mask.copy()
    contracted_size = target_size
    if selected:
        candidate = depth > radii[selected]
        contracted[region] = candidate
        contracted_size = int(np.count_nonzero(candidate))
        contracted_components = ndi.label(candidate, structure=connectivity)[1]

    distinct_geometries = radii.size
    if radii[-1] != maximum:
        radii = np.append(radii, maximum)
        scores = np.append(scores, scores[-1])
    selected_score = float(scores[selected])
    report = {
        "voxel_spacing_um": tuple(float(value) for value in spacing),
        "max_erosion_um": maximum,
        "boundary_tolerance_um": tolerance,
        "radii_um": radii,
        "boundary_recall": scores,
        "selected_radius_um": float(radii[selected]),
        "selected_score": selected_score,
        "distinct_geometries": distinct_geometries,
        "global_optimum_guaranteed": True,
        "score_curve_complete": True,
        "target_size": target_size,
        "reference_size": reference_size,
        "contracted_size": contracted_size,
        "removed_size": target_size - contracted_size,
        "target_components": target_components,
        "contracted_components": contracted_components,
        "target_boundary_empty": target_boundary_empty,
        "reference_boundary_empty": reference_boundary_empty,
        "contracted_boundary_empty": (not contracted_size or target_fills_volume),
        "target_fills_volume": target_fills_volume,
        "all_scores_zero": selected_score == 0.,
        "maximum_at_limit": bool(scores[-1] == selected_score),
    }
    return contracted, report


def _reference_matches(target_sizes, reference_sizes, overlaps, threshold, pairs):
    """Resolve explicit or mutually unique pairs and keep all positive evidence."""
    explicit = {}
    if pairs is not None:
        used_references = set()
        for target, reference in pairs.items():
            for value, sizes, name in ((target, target_sizes, "target"), (reference, reference_sizes, "reference")):
                if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
                    raise TypeError(f"Explicit {name} IDs must be positive integers.")
                if value <= 0 or value not in sizes:
                    raise ValueError(f"Explicit {name} ID {value} is not a positive ID in the raster.")
            if target in explicit or reference in used_references:
                raise ValueError("Explicit pairs must be one-to-one.")
            explicit[int(target)] = int(reference)
            used_references.add(reference)

    evidence = {}
    hits = {}
    reference_counts = {}
    for (target, reference), pair in overlaps.items():
        relative = max(pair["fraction_A"], pair["fraction_B"])
        qualifies = relative >= threshold if threshold is not None else None
        evidence.setdefault(target, {})[reference] = {
            **pair, "relative_overlap": relative, "qualifies": qualifies,
        }
        if qualifies:
            hits.setdefault(target, []).append(reference)
            reference_counts[reference] = reference_counts.get(reference, 0) + 1

    matches = {}
    for target in target_sizes:
        reference = None
        if pairs is not None:
            reference = explicit.get(target)
            status = "omitted_from_pairs"
            if reference is not None:
                status = "matched_explicit" if (target, reference) in overlaps else "explicit_no_intersection"
        elif target not in evidence:
            status = "no_positive_intersection"
        elif target not in hits:
            status = "insufficient_relative_overlap"
        else:
            partners = hits[target]
            reference = _reciprocal_partner(partners, reference_counts)
            if reference is not None:
                status = "matched_reciprocal"
            elif len(partners) > 1:
                status = "one_to_many"
            else:
                status = "many_to_one"
            for partner in partners:
                evidence[target][partner]["qualified_target_count"] = reference_counts[partner]
        matches[target] = reference, status
    return matches, evidence


def _instance_bounds(labels):
    """Find tight native bounds by compacting IDs within bounded blocks."""
    bounds = {}
    if labels.size == 0:
        return bounds
    block_shape = list(labels.shape)
    remaining = 262_144
    for axis in reversed(range(labels.ndim)):
        block_shape[axis] = min(labels.shape[axis], remaining)
        remaining //= block_shape[axis]
    block_counts = tuple((extent + step - 1) // step for extent, step in zip(labels.shape, block_shape))
    for index in np.ndindex(block_counts):
        origin = tuple(i * step for i, step in zip(index, block_shape))
        region = tuple(slice(start, start + step) for start, step in zip(origin, block_shape))
        block = labels[region]
        ids, compact = np.unique(block, return_inverse=True)
        if ids[0] == 0:
            ids = ids[1:]
        else:
            compact += 1
        if ids.size == 0:
            continue
        for label, local in zip(ids, ndi.find_objects(compact.reshape(block.shape), max_label=ids.size)):
            label = int(label)
            native = tuple(slice(start + axis.start, start + axis.stop)
                           for start, axis in zip(origin, local))
            if label in bounds:
                native = tuple(slice(min(previous.start, axis.start), max(previous.stop, axis.stop))
                               for previous, axis in zip(bounds[label], native))
            bounds[label] = native
    return bounds


def _joint_instance_region(target, reference, shape):
    """Keep one acquired voxel of margin outside the joint bounds."""
    return tuple(slice(max(0, min(left.start, right.start) - 1),
                       min(extent, max(left.stop, right.stop) + 1))
                 for left, right, extent in zip(target, reference, shape))


def _check_border_margin_um(margin):
    """Normalize scalar or per-axis physical margins for volumetric QC."""
    if margin is None:
        return None
    if isinstance(margin, Real):
        margin = (margin,) * 3
    if not isinstance(margin, (tuple, list, np.ndarray)) or np.ma.isMaskedArray(margin):
        raise TypeError("border_margin_um must be a real number or a ZYX sequence.")
    if (isinstance(margin, np.ndarray) and margin.ndim != 1) or len(margin) != 3:
        raise ValueError("border_margin_um must contain three entries in ZYX order.")
    values = []
    for value in margin:
        if value is not None:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise TypeError("border_margin_um entries must be real numbers or None.")
            try:
                value = float(value)
            except OverflowError as error:
                raise ValueError("border_margin_um entries must be finite.") from error
            if not 0 <= value < np.inf:
                raise ValueError("border_margin_um entries must be finite and nonnegative.")
        values.append(value)
    return tuple(values)


def _instance_border_qc(border_distances, criteria, spacing):
    """Describe native contact and optional margin hits for each assigned mask."""
    qc = {}
    per_axis = {}
    for name, distances in zip(("target", "reference"), border_distances):
        touches = within = None
        if spacing is None:
            margin = criteria["border_margin_px"]
            if distances is not None:
                distance = min(distances)
                touches = distance == 0
                within = None if margin is None else distance <= margin
        else:
            native_um = touches_axes = within_axes = None
            if distances is not None:
                margin = criteria["border_margin_um"]
                if margin is None:
                    margin = (None,) * 3
                native_um = tuple(distance * step for distance, step in zip(distances, spacing))
                touches_axes = tuple(distance == 0 for distance in distances)
                within_axes = tuple(None if limit is None else distance <= limit
                                    for distance, limit in zip(native_um, margin))
                touches = any(touches_axes)
                within = any(within_axes) if any(limit is not None for limit in margin) else None
            per_axis[f"{name}_border_distances_um"] = native_um
            per_axis[f"{name}_touches_border_axes"] = touches_axes
            per_axis[f"{name}_within_border_margin_axes"] = within_axes
        qc[f"{name}_touches_border"] = touches
        qc[f"{name}_within_border_margin"] = within
    # Retain the COMB-04B order of aggregate touch and margin diagnostics.
    return {
        "target_touches_border": qc["target_touches_border"],
        "reference_touches_border": qc["reference_touches_border"],
        "target_within_border_margin": qc["target_within_border_margin"],
        "reference_within_border_margin": qc["reference_within_border_margin"],
        **per_axis,
    }


def _instance_qc(overlap, recall, reference_pixels, reference_id, border_distances, criteria, spacing):
    """Calculate original and proposed-mask QC, using None for an unavailable proposal."""
    if overlap is not None:
        coverage, iou = overlap["fraction_B"], overlap["iou"]
    elif reference_id is not None:
        coverage = iou = 0.
    else:
        coverage = iou = None
    purity = reference_overlap = None
    if recall is not None:
        reference_overlap = int(np.count_nonzero(reference_pixels))
        if reference_overlap:
            purity = np.count_nonzero(reference_pixels == reference_id) / reference_overlap

    border = _instance_border_qc(border_distances, criteria, spacing)
    qc = {
        "reference_coverage": coverage,
        "boundary_recall": recall,
        "overlap_purity": purity,
        "total_reference_overlap": reference_overlap,
        "original_iou": iou,
        **border,
    }
    failed = []
    if recall is not None:
        for name, value in (("min_reference_coverage", coverage), ("min_boundary_recall", recall),
                            ("min_overlap_purity", purity)):
            limit = criteria[name]
            if limit is not None and (value is None or value < limit):
                failed.append(name)
        if border["target_within_border_margin"] or border["reference_within_border_margin"]:
            failed.append("border_margin_px" if spacing is None else "border_margin_um")
    return qc, failed


def _check_protrusion_recovery_args(args, units):
    """Validate all explicit thresholds before matching, even on empty rasters."""
    if not isinstance(args, Mapping):
        raise TypeError("protrusion_recovery_args must be a mapping or None.")
    names = tuple(f"{name}_{units}" for name in ("max_radius", "min_body_distance", "max_bridge_length"))
    for name in args:
        if name not in names and name != "on_failure":
            raise ValueError(f"Unknown protrusion recovery parameter {name!r} for {units} distances.")
    settings = {}
    for name in names:
        if name not in args:
            raise ValueError(f"protrusion_recovery_args requires {name}.")
        value = args[name]
        if name == names[1] and value is None:
            settings[name] = None
            continue
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number.")
        try:
            value = float(value)
        except OverflowError as error:
            raise ValueError(f"{name} must be finite and nonnegative.") from error
        if not 0 <= value < np.inf:
            raise ValueError(f"{name} must be finite and nonnegative.")
        settings[name] = value
    policy = args.get("on_failure", "reject")
    if not isinstance(policy, str):
        raise TypeError("Protrusion recovery on_failure must be a string.")
    if policy not in ("reject", "keep"):
        raise ValueError("Protrusion recovery on_failure must be 'reject' or 'keep'.")
    settings["on_failure"] = policy
    return settings


def _recovery_boundary_recall(recovered, reference, tolerance, volume_metrics):
    """Score one proposed mask on the existing joint native-grid crop.

    YX uses inner boundary pixel centers. ZYX uses the calibrated B2 face
    centers, their area weights and the existing inclusive distance guard.
    Missing observable boundaries give the same zero score as contraction.
    """
    if volume_metrics is None:
        boundary = find_boundaries(recovered, mode="inner", connectivity=1)
        reference_boundary = find_boundaries(reference, mode="inner", connectivity=1)
        if boundary.any() and reference_boundary.any():
            distance = ndi.distance_transform_edt(~boundary)
            return float((distance[reference_boundary] <= tolerance).mean())
        return 0.

    half_spacing, search_radius, areas = volume_metrics
    faces = _exposed_volume_faces(recovered)
    reference_faces = _exposed_volume_faces(reference)
    if not len(faces) or not len(reference_faces):
        return 0.
    ref_axes = np.nonzero(reference_faces % 2)[1]
    ref_area = np.bincount(ref_axes, minlength=3) @ areas
    hits = _nearest_volume_faces(reference_faces, reference_faces * half_spacing, faces,
                                 half_spacing, tolerance, search_radius)
    return float(np.bincount(ref_axes[hits], minlength=3) @ areas / ref_area)


def refine_segmentation_to_reference(
    target_labels,
    reference_labels,
    *,
    max_erosion_px=None,
    boundary_tolerance_px=None,
    overlap_threshold=None,
    pairs=None,
    min_reference_coverage=None,
    min_boundary_recall=None,
    min_overlap_purity=None,
    border_margin_px=None,
    on_failure="keep",
    voxel_spacing_um=None,
    max_erosion_um=None,
    boundary_tolerance_um=None,
    border_margin_um=None,
    protrusion_recovery_args=None,
):
    """Contract matched target instances and optionally reconnect protrusions.

    Parameters
    ----------
    target_labels, reference_labels : numpy.ndarray
        Aligned native YX or ZYX integer rasters with nonnegative labels. Zero
        denotes background. Positive IDs are independent across rasters.
        Disconnected foreground with one ID belongs to the same instance.
    max_erosion_px : int or None, optional
        Required for YX. Nonnegative integer maximum radius in native pixels.
    boundary_tolerance_px : float or None, optional
        Required for YX. Finite, nonnegative boundary tolerance in native pixels.
    voxel_spacing_um : tuple, list or numpy.ndarray, optional
        Required for ZYX. Three finite, strictly positive native spacings
        in Z, Y, X order, in micrometres.
    max_erosion_um, boundary_tolerance_um : float or None, optional
        Required for ZYX. Finite, nonnegative physical radius cap and
        exposed-face-center tolerance in micrometres.
    overlap_threshold : float or None, optional
        Required for automatic matching, with a value in [0, 1].
        Positive intersections qualify when intersection divided by the
        smaller instance size reaches the threshold. Only unique reciprocal
        qualified pairs match. Supply either this threshold or `pairs`.
    pairs : mapping of int to int or None, optional
        Explicit one-to-one mapping from positive original target IDs to
        positive original reference IDs. Omitted targets are unmatched.
        A supplied pair needs a positive intersection for contraction.
    min_reference_coverage, min_boundary_recall, min_overlap_purity : float or None, optional
        Inclusive lower bounds in [0, 1]. None disables that criterion.
        Coverage uses the original target/reference intersection divided by
        reference size. Purity uses the contracted intersection with the
        assigned reference divided by all positive reference pixels under
        the contracted mask. An undefined purity fails an enabled purity
        criterion. IoU is reported for the original pair.
    border_margin_px : int or None, optional
        YX only. Optional nonnegative integer distance in pixels from the native
        image edge. A pair fails if its original target or reference has a
        pixel at or within the margin. Edge contact is always reported.
    border_margin_um : float, sequence or None, optional
        ZYX only. A finite, nonnegative scalar applies to all axes. A
        ZYX sequence uses finite, nonnegative margins and None for
        disabled axes. None disables the criterion. Original target
        or reference voxel centers at or within the margin of an enabled
        native border fail QC. A singleton axis always touches its border.
    on_failure : {"keep", "reject"}, optional
        Keep the original target by default when unmatched, ambiguous,
        lacking usable boundary agreement, or failing enabled QC.
        "reject" removes that entire original target.
    protrusion_recovery_args : mapping or None, optional
        None preserves ordinary refinement and its report. Recovery needs
        explicit `max_radius_px`, `min_body_distance_px` and
        `max_bridge_length_px` for YX, or the corresponding `_um` keys for
        ZYX. Thresholds are finite and nonnegative. Local thickness radius
        must be strictly below the ceiling. None disables body clearance,
        zero requires exterior foreground and positive clearance is inclusive.
        The bridge length limits the path to enter a candidate component.
        YX assumes unit pixel spacing. ZYX uses `voxel_spacing_um`.
        The nested `on_failure` defaults to "reject", which retains the
        accepted contraction when recovered geometry fails QC. "keep"
        writes the recovered proposal and reports the failed criteria.

    Returns
    -------
    refined : numpy.ndarray
        Independent native raster with the original target shape, dtype and
        IDs. Every retained location belongs to its original target instance.
    report : dict
        Matching settings, contraction parameters and QC criteria, plus
        an `instances` dictionary keyed by original target ID. Records
        include matching status, all positive pair evidence, optional
        contraction diagnostics, QC measurements, failed criteria, reasons,
        output ID and retained size. `contraction_applied` indicates an
        accepted positive-radius edit. Unavailable QC measurements are None.
        In ZYX, the complete volumetric contraction report is retained
        per attempted pair, and sizes count native voxels. Border QC adds
        target/reference border_distances_um, touches_border_axes and
        within_border_margin_axes tuples in ZYX order. Whole tuples are
        None for absent references. Disabled margin entries are None.
        When recovery is configured, the report adds its settings and each
        instance has a `protrusion_recovery` record. It contains the candidate
        and bridge diagnostics, proposed size and component count, proposal
        QC and failure criteria, and the recovery decision. The outer
        `final_size` and `decision` describe the raster that was written.
        The original contraction diagnostics remain available.

    Raises
    ------
    TypeError
        If mask types, ID types or configuration value types are invalid.
    ValueError
        If the shapes, label values, match configuration or QC settings are
        invalid, or the failure policy is unknown.

    Notes
    -----
    Paired masks use `contract_mask_to_reference` in YX and
    `contract_volume_to_reference` in ZYX. Only the parameters for the
    raster's dimensionality apply. Missing observable boundaries or all-zero
    curves count as unusable refinement evidence. A radius at the search
    limit and changes in component count are diagnostics. Original inputs
    are unchanged. Joint mask crops retain one real margin pixel per side,
    clipped at true acquisition edges. The output is a subset of the target.
    Only accepted positive-radius contractions are eligible for recovery.
    The same enabled QC limits are applied to the proposed geometry without
    another contraction search. Purity ignores unlabeled reference background.
    Recovery may connect previously separate parts of an instance. A short
    geometric bridge does not establish a biological attachment.

    Examples
    --------
    >>> target = np.zeros((9, 9), dtype=np.uint64)
    >>> target[2:7, 2:7] = 10
    >>> reference = np.zeros_like(target)
    >>> reference[3:6, 3:6] = 101
    >>> refined, report = refine_segmentation_to_reference(
    ...     target, reference, max_erosion_px=3, boundary_tolerance_px=0, pairs={10: 101},
    ... )
    >>> report["instances"][10]["output_id"]
    10
    """
    for labels in (target_labels, reference_labels):
        if not isinstance(labels, np.ndarray) or np.ma.isMaskedArray(labels):
            raise TypeError("Target and reference must be unmasked integer NumPy arrays.")
    if target_labels.ndim not in (2, 3) or reference_labels.ndim != target_labels.ndim:
        raise ValueError("Both rasters must share two-dimensional YX or three-dimensional ZYX axes.")
    if target_labels.shape != reference_labels.shape:
        raise ValueError("Label rasters must have identical spatial shapes and dimensionality.")
    shape = target_labels.shape
    spacing = volume_metrics = None
    units = "px" if len(shape) == 2 else "um"
    if len(shape) == 2:
        if any(value is not None for value in (
                voxel_spacing_um, max_erosion_um, boundary_tolerance_um, border_margin_um)):
            raise ValueError("Physical contraction and border parameters apply to ZYX rasters only.")
        maximum = _check_contraction_args(max_erosion_px, boundary_tolerance_px)
        tolerance = boundary_tolerance_px
        contraction_args = {"max_erosion_px": maximum, "boundary_tolerance_px": boundary_tolerance_px}
        contract = contract_mask_to_reference
        radius_key = "selected_radius_px"
        border_key = "border_margin_px"
        margin = border_margin_px
        if margin is not None:
            if isinstance(margin, (bool, np.bool_)) or not isinstance(margin, Integral):
                raise TypeError("border_margin_px must be an integer.")
            if margin < 0:
                raise ValueError("border_margin_px must be nonnegative.")
    else:
        if any(value is not None for value in (max_erosion_px, boundary_tolerance_px, border_margin_px)):
            raise ValueError("Pixel contraction and border parameters apply to YX rasters only.")
        spacing, maximum, tolerance, diagonal, areas = _volume_contraction_parameters(
            shape, voxel_spacing_um, max_erosion_um, boundary_tolerance_um,
        )
        if protrusion_recovery_args is not None:
            search_radius = min(tolerance, diagonal) + 32 * np.finfo(float).eps * diagonal
            volume_metrics = spacing / 2, search_radius, areas
        spacing = tuple(float(step) for step in spacing)
        contraction_args = {"voxel_spacing_um": spacing, "max_erosion_um": maximum,
                            "boundary_tolerance_um": tolerance}
        contract = contract_volume_to_reference
        radius_key = "selected_radius_um"
        border_key = "border_margin_um"
        margin = _check_border_margin_um(border_margin_um)

    if pairs is None and overlap_threshold is None:
        raise ValueError("Automatic matching requires overlap_threshold.")
    if pairs is not None:
        if not isinstance(pairs, Mapping):
            raise TypeError("pairs must be a mapping from target IDs to reference IDs.")
        if overlap_threshold is not None:
            raise ValueError("Specify either pairs or overlap_threshold.")
    if not isinstance(on_failure, str):
        raise TypeError("on_failure must be a string.")
    if on_failure not in ("keep", "reject"):
        raise ValueError("on_failure must be 'keep' or 'reject'.")

    criteria = {
        "min_reference_coverage": min_reference_coverage,
        "min_boundary_recall": min_boundary_recall,
        "min_overlap_purity": min_overlap_purity,
        border_key: margin,
    }
    for name in ("overlap_threshold", "min_reference_coverage", "min_boundary_recall", "min_overlap_purity"):
        value = overlap_threshold if name == "overlap_threshold" else criteria[name]
        if value is not None:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real number.")
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite and in [0, 1].")

    recovery_settings = None
    if protrusion_recovery_args is not None:
        recovery_settings = _check_protrusion_recovery_args(protrusion_recovery_args, units)
        recovery_spacing = (1., 1.) if spacing is None else spacing
        max_radius = recovery_settings[f"max_radius_{units}"]
        min_body_distance = recovery_settings[f"min_body_distance_{units}"]
        max_bridge_length = recovery_settings[f"max_bridge_length_{units}"]

    target_labels = np.asarray(target_labels)
    reference_labels = np.asarray(reference_labels)
    target_sizes, reference_sizes, overlaps = compute_instance_overlaps(target_labels, reference_labels)
    matches, evidence = _reference_matches(target_sizes, reference_sizes, overlaps, overlap_threshold, pairs)
    target_bounds = _instance_bounds(target_labels) if target_sizes else {}
    reference_bounds = _instance_bounds(reference_labels) if any(ref is not None for ref, _ in matches.values()) else {}
    refined = target_labels.copy()
    instances = {}
    for target, (reference, status) in matches.items():
        target_region = target_bounds[target]
        reference_region = reference_bounds.get(reference)
        target_distances = tuple(min(axis.start, extent - axis.stop) for axis, extent in zip(target_region, shape))
        reference_distances = None
        if reference_region is not None:
            reference_distances = tuple(min(axis.start, extent - axis.stop)
                                        for axis, extent in zip(reference_region, shape))
        overlap = overlaps.get((target, reference))
        contraction = reference_pixels = None
        reasons = []
        if overlap is None:
            reasons.append(status)
        else:
            region = _joint_instance_region(target_region, reference_region, shape)
            target_mask = target_labels[region] == target
            reference_crop = reference_labels[region]
            reference_mask = reference_crop == reference
            contracted, contraction = contract(target_mask, reference_mask, **contraction_args)
            reference_pixels = reference_crop[contracted]
            if contraction["target_boundary_empty"]:
                reasons.append("empty_target_boundary")
            if contraction["reference_boundary_empty"]:
                reasons.append("empty_reference_boundary")
            if contraction["all_scores_zero"]:
                reasons.append("zero_boundary_recall")

        border_distances = target_distances, reference_distances
        recall = None if contraction is None else contraction["selected_score"]
        qc, failed = _instance_qc(
            overlap, recall, reference_pixels, reference, border_distances, criteria, spacing,
        )
        reasons.extend(failed)
        size = target_sizes[target]
        final_size = size
        output_id = target
        applied = False
        if recovery_settings is not None:
            recovery = {
                "status": "not_attempted", "reason": "contraction_unsuccessful",
                "detection": None, "bridge": None, "proposed_size": None,
                "proposed_components": None, "proposed_qc": None, "failed_criteria": [],
            }
        if reasons:
            decision = "kept_on_failure"
            if on_failure == "reject":
                refined[target_region][target_labels[target_region] == target] = 0
                final_size, output_id = 0, None
                decision = "rejected_target"
        elif contraction[radius_key]:
            final_mask = contracted
            final_size = contraction["contracted_size"]
            decision = "refined"
            reasons.append("accepted_contraction")
            applied = True
            if recovery_settings is not None:
                candidates, detection = detect_protrusions(
                    target_mask, reference_mask, spacing=recovery_spacing, max_radius=max_radius,
                    min_body_distance=min_body_distance,
                )
                proposed, bridge = recover_protrusions(
                    target_mask, contracted, candidates, spacing=recovery_spacing,
                    max_bridge_length=max_bridge_length,
                )
                recovery.update(detection=detection, bridge=bridge, proposed_size=bridge["recovered_size"])
                if bridge["added_size"]:
                    proposed_recall = _recovery_boundary_recall(proposed, reference_mask, tolerance, volume_metrics)
                    proposed_qc, recovery_failed = _instance_qc(
                        overlap, proposed_recall, reference_crop[proposed], reference,
                        border_distances, criteria, spacing,
                    )
                    connectivity = ndi.generate_binary_structure(proposed.ndim, proposed.ndim)
                    recovery.update(proposed_qc=proposed_qc, failed_criteria=recovery_failed,
                                    proposed_components=ndi.label(proposed, structure=connectivity)[1])
                    if recovery_failed and recovery_settings["on_failure"] == "reject":
                        recovery.update(status="rejected", reason="recovered_qc_failed")
                    else:
                        recovery.update(status="accepted",
                                        reason="kept_after_failed_qc" if recovery_failed else None)
                        final_mask = proposed
                        final_size = bridge["recovered_size"]
                        decision = "refined_with_recovery"
                else:
                    recovery.update(status="unnecessary",
                                    reason="no_added_foreground" if detection["candidate_size"] else "no_candidates",
                                    proposed_qc=qc.copy(), proposed_components=contraction["contracted_components"])
            refined[region][target_mask & ~final_mask] = 0
        else:
            decision = "accepted_unchanged"
            reasons.append("selected_zero_radius")
            if recovery_settings is not None:
                recovery.update(status="unnecessary", reason="selected_zero_radius")

        instances[target] = {
            "target_id": target, "reference_id": reference, "matching_status": status,
            "overlaps": evidence.get(target, {}), "contraction": contraction, "qc": qc,
            "failed_criteria": failed, "reasons": reasons, "original_size": size,
            "final_size": final_size, "output_id": output_id, "decision": decision,
            "contraction_applied": applied,
        }
        if recovery_settings is not None:
            instances[target]["protrusion_recovery"] = recovery
    report = {
        "matching_method": "explicit" if pairs is not None else "reciprocal",
        "overlap_threshold": overlap_threshold, **contraction_args, "qc_criteria": criteria,
        "on_failure": on_failure, "instances": instances,
    }
    if recovery_settings is not None:
        report["protrusion_recovery_args"] = recovery_settings
    return refined, report
