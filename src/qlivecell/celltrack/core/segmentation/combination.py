"""Combine independently predicted instance labels on a native spatial grid."""

from numbers import Integral, Real

import numpy as np

from ..dataclasses import MAX_CELL_LABEL
from .overlap import compute_instance_overlaps


def _write_labels(combined, source, output_labels):
    """Write remapped source pixels only into unoccupied positions.

    The mapping contains every positive source ID in ascending order.
    Rejected IDs map to zero. Temporary arrays are bounded by the block
    size, apart from the two lookup arrays with one entry per source ID.
    """
    source_ids = np.fromiter(output_labels, dtype=source.dtype, count=len(output_labels))
    combined_ids = np.fromiter(output_labels.values(), dtype=combined.dtype, count=len(output_labels))
    source_flat = source.reshape(-1) if source.flags.c_contiguous else source.flat
    combined_flat = combined.reshape(-1)
    block_size = 1_048_576
    for start in range(0, source.size, block_size):
        stop = min(start + block_size, source.size)
        labels = source_flat[start:stop]
        target = combined_flat[start:stop]
        free = (target == 0) & (labels != 0)
        target[free] = combined_ids[np.searchsorted(source_ids, labels[free])]


def _reference_consensus(segmentations, combined, overlap_threshold, min_agreement):
    """Keep complete reference masks backed by unique reciprocal matches.

    Compare each supporting source with the original reference. Record
    positive intersections sparsely. A missing source key means that no
    detection from that source intersects the reference instance.
    """
    reference = np.asarray(segmentations[0])
    instances = {}
    for source_index in range(1, len(segmentations)):
        sizes, _, overlaps = compute_instance_overlaps(reference, segmentations[source_index])
        if source_index == 1:
            for label in sorted(sizes):
                instances[label] = {
                    "source_index": 0,
                    "original_id": label,
                    "original_size": sizes[label],
                    "agreement_count": 1,
                    "support": {},
                }

        reference_hits = {}
        source_hits = {}
        for (reference_id, source_id), pair in overlaps.items():
            relative = max(pair["fraction_A"], pair["fraction_B"])
            qualifies = relative >= overlap_threshold
            if qualifies:
                reference_hits.setdefault(reference_id, []).append(source_id)
                source_hits[source_id] = source_hits.get(source_id, 0) + 1
            support = instances[reference_id]["support"].setdefault(
                source_index, {"status": "insufficient_overlap", "supporting_id": None, "overlaps": []},
            )
            support["overlaps"].append({
                "original_id": source_id,
                **pair,
                "relative_overlap": relative,
                "qualifies": qualifies,
            })

        for reference_id, hits in reference_hits.items():
            instance = instances[reference_id]
            support = instance["support"][source_index]
            if len(hits) == 1 and source_hits[hits[0]] == 1:
                support["status"] = "supported"
                support["supporting_id"] = hits[0]
                instance["agreement_count"] += 1
            else:
                support["status"] = "ambiguous"

    output_labels = {}
    instance_count = 0
    for label, instance in instances.items():
        if instance["agreement_count"] >= min_agreement:
            instance_count += 1
            instance["output_id"] = instance_count
            instance["retained_size"] = instance["original_size"]
            instance["decision"] = "accepted_unchanged"
        else:
            instance["output_id"] = None
            instance["retained_size"] = 0
            instance["decision"] = "rejected_insufficient_agreement"
        output_labels[label] = instance["output_id"] or 0
    if instance_count:
        _write_labels(combined, reference, output_labels)

    report = {
        "method": "consensus",
        "mode": "reference",
        "overlap_threshold": float(overlap_threshold),
        "min_agreement": int(min_agreement),
        "source_count": len(segmentations),
        "reference_instances": instances,
        "instance_count": instance_count,
        "fits_qlivecell_label_capacity": instance_count <= int(MAX_CELL_LABEL) + 1,
    }
    return combined, report


def combine_segmentations(segmentations, *, method="complementary", overlap_threshold,
                          mode=None, min_agreement=None):
    """Combine aligned instances by priority or by reference agreement.

    Parameters
    ----------
    segmentations : list or tuple of numpy.ndarray
        At least one integer label raster. All arrays describe the same
        native YX image or ZYX volume. Zero is background and equal positive
        IDs belong to one instance, including disconnected components.
        IDs are independent across sources. The caller establishes spatial
        alignment and correspondence to the same observation.
    method : str, optional
        "complementary" adds detections in priority order. "consensus"
        keeps reference instances supported by enough independent sources.
    overlap_threshold : real
        Required finite threshold in [0, 1]. Relative overlap is
        intersection / min(instance sizes). In complementary mode, any
        positive pair reaching the threshold rejects the incoming mask.
        Below it, retain unoccupied pixels. In consensus, threshold-qualified
        positive pairs vote only when each partner is unique in that source.
    mode : str or None, optional
        Consensus mode. None selects "reference", the first input raster.
    min_agreement : int, optional
        Required for consensus. Number of votes needed, including one
        from the reference, between 2 and the total source count.

    Returns
    -------
    combined : numpy.ndarray
        Label raster on the input grid with background zero. IDs are
        consecutive from one, ordered by source priority and then by
        ascending original ID within each source. A single input keeps
        its complete instance geometry. The dtype is uint32, or uint64
        when the grid alone could exceed the uint32 ID capacity.
    report : dict
        "method" and "overlap_threshold" record the supplied settings.
        For consensus, "mode", "min_agreement", and "source_count" record
        the vote settings. "reference_instances" maps original reference
        IDs to their vote counts, exact retained size, output ID and
        decision. Each record maps intersecting sources in "support" to
        their vote status, supporting ID and positive overlap pairs. An
        absent source index indicates a missing intersecting detection.

        For complementary segmentation, "sources" is a list of
        dictionaries keyed by original instance ID.
        Each record gives the source, original and output IDs, original
        and retained sizes, shared and removed sizes, all positive pair
        overlaps, and its decision. "shared_size" counts intersections
        with the retained raster before the decision. "removed_size"
        counts all discarded pixels, including the entire mask on
        rejection. "fits_qlivecell_label_capacity" describes whether
        the number of retained IDs fits the current persistent raster
        representation. Combination itself is independent of that limit.

    Raises
    ------
    TypeError
        If a source is not an unmasked NumPy array or has an invalid dtype.
    ValueError
        If the input list, method, threshold, shape or label values are invalid.

    Notes
    -----
    Input arrays remain untouched. Consensus retains the complete geometry
    of accepted reference masks. A contained instance gives relative
    overlap one even if its partner is much larger. Supporting sources
    vote independently and retain no pixels. Complementary trimming may
    disconnect a lower-priority mask and all pieces keep its ID.
    Pair metrics describe geometric agreement and do not establish
    biological identity. The output requires one dense raster. Overlap
    counting and label assignment process blocks, and the report grows
    with the number of instances and positive overlap pairs.
    """
    if method not in ("complementary", "consensus"):
        raise ValueError("method must be 'complementary' or 'consensus'.")
    if (isinstance(overlap_threshold, (bool, np.bool_))
            or not isinstance(overlap_threshold, Real)
            or not 0 <= overlap_threshold <= 1):
        raise ValueError("overlap_threshold must be a finite real number in [0, 1].")
    if not isinstance(segmentations, (list, tuple)) or not segmentations:
        raise ValueError("Provide a nonempty list or tuple of segmentation rasters.")
    for source in segmentations:
        if not isinstance(source, np.ndarray) or np.ma.isMaskedArray(source):
            raise TypeError("Label rasters must be NumPy arrays without masks.")
        if source.ndim not in (2, 3) or source.shape != segmentations[0].shape:
            raise ValueError("Label rasters must have identical YX or ZYX spatial shapes.")

    if method == "consensus":
        if mode not in (None, "reference"):
            raise ValueError("Only mode='reference' is supported for consensus.")
        if (isinstance(min_agreement, (bool, np.bool_))
                or not isinstance(min_agreement, Integral)
                or not 2 <= min_agreement <= len(segmentations)):
            raise ValueError("min_agreement must be an integer from 2 to the number of sources.")
    elif mode is not None or min_agreement is not None:
        raise TypeError("mode and min_agreement are only supported for consensus.")

    first = segmentations[0]
    dtype = np.uint32 if first.size <= np.iinfo(np.uint32).max else np.uint64
    combined = np.zeros(first.shape, dtype=dtype)
    if method == "consensus":
        return _reference_consensus(segmentations, combined, overlap_threshold, min_agreement)
    sources = []
    origins = [None]
    for source_index, source in enumerate(segmentations):
        source = np.asarray(source)
        retained_sizes, original_sizes, overlaps = compute_instance_overlaps(combined, source)
        instances = {}
        for label in sorted(original_sizes):
            instances[label] = {
                "source_index": source_index,
                "original_id": label,
                "original_size": original_sizes[label],
                "shared_size": 0,
                "overlaps": [],
            }
        for (retained_id, label), pair in overlaps.items():
            previous_source, previous_id = origins[retained_id]
            instances[label]["overlaps"].append({
                "source_index": previous_source,
                "original_id": previous_id,
                "output_id": retained_id,
                "retained_size": retained_sizes[retained_id],
                **pair,
                "relative_overlap": max(pair["fraction_A"], pair["fraction_B"]),
            })
            instances[label]["shared_size"] += pair["intersection"]

        output_labels = {}
        first_id = len(origins)
        for label, instance in instances.items():
            original_size = instance["original_size"]
            retained_size = original_size - instance["shared_size"]
            output_id = None
            if any(pair["relative_overlap"] >= overlap_threshold for pair in instance["overlaps"]):
                decision = "rejected_high_overlap"
                retained_size = 0
            elif retained_size == 0:
                decision = "rejected_empty"
            else:
                output_id = len(origins)
                origins.append((source_index, label))
                decision = "accepted_unchanged" if retained_size == original_size else "accepted_trimmed"

            output_labels[label] = 0 if output_id is None else output_id
            instance["output_id"] = output_id
            instance["retained_size"] = retained_size
            instance["removed_size"] = original_size - retained_size
            instance["decision"] = decision
        if len(origins) > first_id:
            _write_labels(combined, source, output_labels)
        sources.append(instances)

    instance_count = len(origins) - 1
    report = {
        "method": method,
        "overlap_threshold": float(overlap_threshold),
        "sources": sources,
        "instance_count": instance_count,
        "fits_qlivecell_label_capacity": instance_count <= int(MAX_CELL_LABEL) + 1,
    }
    return combined, report
