"""Geometry-based protrusion identification and recovery on native Boolean masks."""

from numbers import Real

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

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


def _foreground_graph(mask, spacing, size):
    """Build a symmetric CSR graph of face neighbors in native row-major order.

    Each foreground site gets one integer node ID. The dense ID array covers
    only the input crop. Sparse edges carry the spacing of their common axis.
    """
    nodes = np.full(mask.shape, -1, dtype=np.intp)
    nodes[mask] = np.arange(size)
    rows, columns, weights = [], [], []
    for axis, step in enumerate(spacing):
        lower = [slice(None)] * mask.ndim
        upper = lower.copy()
        lower[axis] = slice(None, -1)
        upper[axis] = slice(1, None)
        left, right = nodes[tuple(lower)], nodes[tuple(upper)]
        neighbors = (left >= 0) & (right >= 0)
        first, second = left[neighbors], right[neighbors]
        cost = np.full(first.size, step)
        rows.extend((first, second))
        columns.extend((second, first))
        weights.extend((cost, cost))

    return coo_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(columns))),
                      shape=(size, size)).tocsr()


def recover_protrusions(original_mask, contracted_mask, candidates, *, spacing,
                        max_bridge_length):
    """Reconnect selected protrusions to the contracted core on the native grid.

    Parameters
    ----------
    original_mask, contracted_mask, candidates : numpy.ndarray
        Unmasked Boolean arrays of the same aligned YX or ZYX shape. The
        contracted and candidate foreground must belong to the original mask.
        They may overlap one another. The input arrays remain unchanged.
    spacing : tuple, list or numpy.ndarray
        Finite, strictly positive step lengths in native YX or ZYX order.
        Use one distance unit, for example micrometres, for every axis.
    max_bridge_length : float
        Finite, nonnegative maximum path length from the original contracted
        foreground to any site in a candidate component. Equality is
        accepted. A zero limit accepts only components overlapping the core,
        including the rest of each accepted component. An adjacent exterior
        site still costs one physical axis step.

    Returns
    -------
    recovered_mask : numpy.ndarray
        Independent native-shape Boolean array containing the unchanged
        contracted foreground, accepted whole components and their paths.
        An empty core yields an empty result.
    report : dict
        Contains `spacing`, `max_bridge_length`, original, contracted and
        recovered sizes, added candidate and connector sizes, and face-
        connected component counts. `components` lists the one-based
        candidate component ID, candidate size, connection distance,
        acceptance and failure reason in native scan order. Distances are
        None for components without a path. A path longer than float64 can
        represent is reported as infinity and exceeds any finite limit.

    Raises
    ------
    TypeError
        If masks, spacing or the bridge limit have unsupported types.
        Boolean numbers are rejected.
    ValueError
        If shapes, subset relationships, calibration or the limit are invalid.

    Notes
    -----
    SciPy's multi-source Dijkstra algorithm uses 4 neighbors in YX and 6 in
    ZYX, with physical axis lengths as edge weights. Paths stay inside the
    acquired original foreground and start only at the input core. The first
    native row-major site wins a tie between candidate endpoints. Equal-cost
    routes use the predecessors returned by SciPy with native row-major nodes,
    sorted neighbors and ordered seeds. Distances and the inclusive limit
    comparison use float64. No outside padding or interpolation is used.

    The graph, labels and search arrays cover the original foreground crop.
    Along an allowed route the function adds only the selected path sites
    beyond the accepted candidate foreground. A short bridge can admit a long
    protrusion. Mathematical connectivity alone does not establish a correct
    biological attachment.

    Examples
    --------
    >>> original = np.ones((1, 6), dtype=bool)
    >>> core = np.array([[True, True, False, False, False, False]])
    >>> candidates = np.array([[False, False, False, True, True, True]])
    >>> recovered, report = recover_protrusions(
    ...     original, core, candidates, spacing=(1., 0.5), max_bridge_length=1.,
    ... )
    >>> bool(recovered.all()), report["added_connector_size"]
    (True, 1)
    """
    masks = (original_mask, contracted_mask, candidates)
    for mask in masks:
        if (not isinstance(mask, np.ndarray) or np.ma.isMaskedArray(mask)
                or mask.dtype != np.bool_):
            raise TypeError("Original, contracted and candidate masks must be unmasked Boolean NumPy arrays.")
    if original_mask.ndim not in (2, 3) or any(mask.shape != original_mask.shape for mask in masks):
        raise ValueError("Original, contracted and candidate masks must have the same native YX or ZYX shape.")
    if not isinstance(spacing, (tuple, list, np.ndarray)) or np.ma.isMaskedArray(spacing):
        raise TypeError("spacing must be a sequence of real numbers.")
    if ((isinstance(spacing, np.ndarray) and spacing.ndim != 1)
            or len(spacing) != original_mask.ndim):
        raise ValueError("spacing must contain one value per native axis.")

    values = []
    parameters = [("spacing", step) for step in spacing] + [("max_bridge_length", max_bridge_length)]
    for name, value in parameters:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(f"{name} requires real numbers.")
        message = ("spacing must contain finite, strictly positive numbers." if name == "spacing"
                   else "max_bridge_length must be finite and nonnegative.")
        try:
            value = float(value)
        except OverflowError as error:
            raise ValueError(message) from error
        if not 0 <= value < np.inf or (name == "spacing" and value == 0):
            raise ValueError(message)
        values.append(value)
    spacing, max_bridge_length = tuple(values[:-1]), values[-1]

    original_mask, contracted_mask, candidates = map(np.asarray, masks)
    original_size = np.count_nonzero(original_mask)
    contracted_size = np.count_nonzero(contracted_mask)
    candidate_size = np.count_nonzero(candidates)
    region = []
    for axis in range(original_mask.ndim):
        other_axes = tuple(i for i in range(original_mask.ndim) if i != axis)
        occupied = np.flatnonzero(original_mask.any(axis=other_axes))
        region.append(slice(occupied[0], occupied[-1] + 1) if occupied.size else slice(0, 0))
    region = tuple(region)
    original, core, desired = original_mask[region], contracted_mask[region], candidates[region]
    if np.count_nonzero(core & original) != contracted_size:
        raise ValueError("contracted_mask must be a subset of original_mask.")
    if np.count_nonzero(desired & original) != candidate_size:
        raise ValueError("candidates must be a subset of original_mask.")

    structure = ndi.generate_binary_structure(original.ndim, 1)
    original_labels, original_count = ndi.label(original, structure=structure)
    anchored_labels = np.zeros(original_count + 1, dtype=bool)
    anchored_labels[original_labels[core]] = True
    # Graph lengths may overflow float64. Keep topological reachability separate.
    reachable_labels = anchored_labels[original_labels[desired]]
    del original_labels
    _, contracted_count = ndi.label(core, structure=structure)
    pieces, component_count = ndi.label(desired, structure=structure)
    groups = pieces[desired]
    sizes = np.bincount(groups, minlength=component_count + 1)
    reachable = np.zeros(component_count + 1, dtype=bool)
    reachable[groups[reachable_labels]] = True
    distances = np.full(component_count + 1, np.inf)
    accepted = np.zeros(component_count + 1, dtype=bool)
    recovered = contracted_mask.copy()
    local = recovered[region]

    if contracted_size and candidate_size:
        graph = _foreground_graph(original, spacing, original_size)
        anchored = core[original]
        distance, parent, sources = dijkstra(graph, indices=np.flatnonzero(anchored),
                                             min_only=True, return_predecessors=True)
        del graph, sources
        starts = np.flatnonzero(desired[original])
        order = np.lexsort((starts, distance[starts], groups))
        starts, ordered_groups = starts[order], groups[order]
        first = np.r_[True, ordered_groups[1:] != ordered_groups[:-1]]
        starts, selected_groups = starts[first], ordered_groups[first]
        distances[selected_groups] = distance[starts]
        within_bridge = distance[starts] <= max_bridge_length
        accepted[selected_groups[within_bridge]] = True

        route = np.zeros(original_size, dtype=bool)
        for node in starts[within_bridge]:
            # Shared predecessor chains only need to be traced once.
            while not anchored[node] and not route[node]:
                route[node] = True
                node = parent[node]
        local[original] = anchored | accepted[pieces[original]] | route

    components = []
    for label in range(1, component_count + 1):
        success = bool(accepted[label])
        reason = None
        if not success:
            reason = "bridge_too_long" if reachable[label] else "no_path_to_core"
        components.append({
            "label": label,
            "candidate_size": int(sizes[label]),
            "connection_distance": float(distances[label]) if reachable[label] else None,
            "accepted": success,
            "reason": reason,
        })

    recovered_size = np.count_nonzero(local)
    added_size = recovered_size - contracted_size
    added_candidates = np.count_nonzero(local & desired) - np.count_nonzero(core & desired)
    _, recovered_count = ndi.label(local, structure=structure)
    accepted_count = np.count_nonzero(accepted)
    report = {
        "spacing": spacing,
        "max_bridge_length": max_bridge_length,
        "original_size": original_size,
        "contracted_size": contracted_size,
        "recovered_size": recovered_size,
        "added_size": added_size,
        "added_candidate_size": added_candidates,
        "added_connector_size": added_size - added_candidates,
        "candidate_component_count": component_count,
        "accepted_components": accepted_count,
        "unsuccessful_components": component_count - accepted_count,
        "original_component_count": original_count,
        "contracted_component_count": contracted_count,
        "recovered_component_count": recovered_count,
        "components": components,
    }
    return recovered, report
