"""Refine explicitly paired binary masks on their native spatial grid."""

from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

from .combination import _reciprocal_partner
from .overlap import compute_instance_overlaps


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
    """Find tight YX bounds in slabs, compacting only the IDs in each slab.

    Compact indices avoid allocating an array indexed by an external ID.
    Returned bounds are (y0, y1, x0, x1) with exclusive upper limits.
    """
    bounds = {}
    if labels.size == 0:
        return bounds
    rows_per_block = max(1, 262_144 // labels.shape[1])
    for start in range(0, labels.shape[0], rows_per_block):
        block = labels[start:start + rows_per_block]
        ids, compact = np.unique(block, return_inverse=True)
        if ids[0] == 0:
            ids = ids[1:]
        else:
            compact += 1
        if ids.size == 0:
            continue
        for label, (y, x) in zip(ids, ndi.find_objects(compact.reshape(block.shape), max_label=ids.size)):
            label = int(label)
            y0, y1, x0, x1 = start + y.start, start + y.stop, x.start, x.stop
            if label in bounds:
                old_y0, old_y1, old_x0, old_x1 = bounds[label]
                y0, y1 = min(y0, old_y0), max(y1, old_y1)
                x0, x1 = min(x0, old_x0), max(x1, old_x1)
            bounds[label] = y0, y1, x0, x1
    return bounds


def _instance_qc(overlap, contraction, reference_pixels, reference_id, border_distances, criteria):
    """Calculate original and contracted measurements and optional QC failures."""
    if overlap is not None:
        coverage, iou = overlap["fraction_B"], overlap["iou"]
    elif reference_id is not None:
        coverage = iou = 0.
    else:
        coverage = iou = None
    purity = reference_overlap = recall = None
    if contraction is not None:
        reference_overlap = int(np.count_nonzero(reference_pixels))
        if reference_overlap:
            purity = np.count_nonzero(reference_pixels == reference_id) / reference_overlap
        recall = contraction["selected_score"]

    target_distance, reference_distance = border_distances
    margin = criteria["border_margin_px"]
    target_in_margin = None if margin is None else target_distance <= margin
    reference_in_margin = None if margin is None or reference_distance is None else reference_distance <= margin
    qc = {
        "reference_coverage": coverage,
        "boundary_recall": recall,
        "overlap_purity": purity,
        "total_reference_overlap": reference_overlap,
        "original_iou": iou,
        "target_touches_border": target_distance == 0,
        "reference_touches_border": None if reference_distance is None else reference_distance == 0,
        "target_within_border_margin": target_in_margin,
        "reference_within_border_margin": reference_in_margin,
    }
    failed = []
    if contraction is not None:
        for name, value in (("min_reference_coverage", coverage), ("min_boundary_recall", recall),
                            ("min_overlap_purity", purity)):
            limit = criteria[name]
            if limit is not None and (value is None or value < limit):
                failed.append(name)
        if target_in_margin or reference_in_margin:
            failed.append("border_margin_px")
    return qc, failed


def refine_segmentation_to_reference(
    target_labels,
    reference_labels,
    *,
    max_erosion_px,
    boundary_tolerance_px,
    overlap_threshold=None,
    pairs=None,
    min_reference_coverage=None,
    min_boundary_recall=None,
    min_overlap_purity=None,
    border_margin_px=None,
    on_failure="keep",
):
    """Contract matched target instances against reference boundaries.

    Parameters
    ----------
    target_labels, reference_labels : numpy.ndarray
        Aligned native YX integer rasters with nonnegative labels. Zero
        denotes background. Positive IDs are independent across rasters.
        Disconnected pixels with one ID belong to the same instance.
    max_erosion_px : int
        Nonnegative integer maximum trial radius, in native pixels.
    boundary_tolerance_px : float
        Finite nonnegative boundary tolerance, in native pixels.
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
        reference area. Purity uses the contracted intersection with the
        assigned reference divided by all positive reference pixels under
        the contracted mask. An undefined purity fails an enabled purity
        criterion. IoU is reported for the original pair.
    border_margin_px : int or None, optional
        Optional nonnegative integer distance in pixels from the native
        image edge. A pair fails if its original target or reference has a
        pixel at or within the margin. Edge contact is always reported.
    on_failure : {"keep", "reject"}, optional
        Keep the original target by default when unmatched, ambiguous,
        lacking usable boundary agreement, or failing enabled QC.
        "reject" removes that entire original target.

    Returns
    -------
    refined : numpy.ndarray
        Independent native YX raster with the original target dtype and IDs.
        Every retained pixel belongs to its original target instance.
    report : dict
        Matching settings, contraction parameters and QC criteria, plus
        an `instances` dictionary keyed by original target ID. Records
        include matching status, all positive pair evidence, optional
        contraction diagnostics, QC measurements, failed criteria, reasons,
        output ID and retained size. `contraction_applied` indicates an
        accepted positive-radius edit. Unavailable QC measurements are None.

    Raises
    ------
    TypeError
        If mask types, ID types or configuration value types are invalid.
    ValueError
        If the shapes, label values, match configuration or QC settings are
        invalid, or the failure policy is unknown.

    Notes
    -----
    For paired masks, `contract_mask_to_reference` controls the entire
    numerical sweep. Missing target/reference inner boundaries or all-zero
    curves count as unusable refinement evidence. A radius at the search
    limit and changes in component count are diagnostics. Original inputs
    are unchanged. Joint mask crops retain one real margin pixel per side,
    clipped at true image edges. No reference pixels are added to the output.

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
    max_erosion_px = _check_contraction_args(max_erosion_px, boundary_tolerance_px)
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
        "border_margin_px": border_margin_px,
    }
    for name in ("overlap_threshold", "min_reference_coverage", "min_boundary_recall", "min_overlap_purity"):
        value = overlap_threshold if name == "overlap_threshold" else criteria[name]
        if value is not None:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real number.")
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite and in [0, 1].")
    if border_margin_px is not None:
        if isinstance(border_margin_px, (bool, np.bool_)) or not isinstance(border_margin_px, Integral):
            raise TypeError("border_margin_px must be an integer.")
        if border_margin_px < 0:
            raise ValueError("border_margin_px must be nonnegative.")

    for labels in (target_labels, reference_labels):
        if not isinstance(labels, np.ndarray) or np.ma.isMaskedArray(labels):
            raise TypeError("Target and reference must be unmasked integer NumPy arrays.")
        if labels.ndim != 2:
            raise ValueError("Target and reference must have native two-dimensional YX shape.")
    target_labels = np.asarray(target_labels)
    reference_labels = np.asarray(reference_labels)
    target_sizes, reference_sizes, overlaps = compute_instance_overlaps(target_labels, reference_labels)
    matches, evidence = _reference_matches(target_sizes, reference_sizes, overlaps, overlap_threshold, pairs)
    target_bounds = _instance_bounds(target_labels) if target_sizes else {}
    reference_bounds = _instance_bounds(reference_labels) if any(ref is not None for ref, _ in matches.values()) else {}
    height, width = target_labels.shape
    refined = target_labels.copy()
    instances = {}
    for target, (reference, status) in matches.items():
        y0, y1, x0, x1 = target_bounds[target]
        target_distance = min(y0, height-y1, x0, width-x1)
        reference_distance = None
        if reference is not None:
            ry0, ry1, rx0, rx1 = reference_bounds[reference]
            reference_distance = min(ry0, height-ry1, rx0, width-rx1)
        overlap = overlaps.get((target, reference))
        contraction = reference_pixels = None
        reasons = []
        if overlap is None:
            reasons.append(status)
        else:
            # One in-image margin preserves the original boundary at the crop edges.
            region = np.s_[max(0, min(y0, ry0)-1):min(height, max(y1, ry1)+1),
                           max(0, min(x0, rx0)-1):min(width, max(x1, rx1)+1)]
            target_mask = target_labels[region] == target
            reference_region = reference_labels[region]
            contracted, contraction = contract_mask_to_reference(
                target_mask, reference_region == reference, max_erosion_px=max_erosion_px,
                boundary_tolerance_px=boundary_tolerance_px,
            )
            reference_pixels = reference_region[contracted]
            if contraction["target_boundary_empty"]:
                reasons.append("empty_target_boundary")
            if contraction["reference_boundary_empty"]:
                reasons.append("empty_reference_boundary")
            if contraction["all_scores_zero"]:
                reasons.append("zero_boundary_recall")

        qc, failed = _instance_qc(
            overlap, contraction, reference_pixels, reference,
            (target_distance, reference_distance), criteria,
        )
        reasons.extend(failed)
        size = target_sizes[target]
        final_size = size
        output_id = target
        applied = False
        if reasons:
            decision = "kept_on_failure"
            if on_failure == "reject":
                region = np.s_[y0:y1, x0:x1]
                refined[region][target_labels[region] == target] = 0
                final_size, output_id = 0, None
                decision = "rejected_target"
        elif contraction["selected_radius_px"]:
            refined[region][target_mask & ~contracted] = 0
            final_size = contraction["contracted_size"]
            decision = "refined"
            reasons.append("accepted_contraction")
            applied = True
        else:
            decision = "accepted_unchanged"
            reasons.append("selected_zero_radius")

        instances[target] = {
            "target_id": target, "reference_id": reference, "matching_status": status,
            "overlaps": evidence.get(target, {}), "contraction": contraction, "qc": qc,
            "failed_criteria": failed, "reasons": reasons, "original_size": size,
            "final_size": final_size, "output_id": output_id, "decision": decision,
            "contraction_applied": applied,
        }
    report = {
        "matching_method": "explicit" if pairs is not None else "reciprocal",
        "overlap_threshold": overlap_threshold, "max_erosion_px": max_erosion_px,
        "boundary_tolerance_px": boundary_tolerance_px, "qc_criteria": criteria,
        "on_failure": on_failure, "instances": instances,
    }
    return refined, report
