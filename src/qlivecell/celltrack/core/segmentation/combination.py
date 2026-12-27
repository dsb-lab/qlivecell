"""Combine independently predicted instance labels on a native spatial grid."""

from collections import Counter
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


def _reciprocal_partner(hits, partner_counts):
    """Return the sole qualified partner if it has no other qualified match."""
    if len(hits) == 1 and partner_counts[hits[0]] == 1:
        return hits[0]
    return None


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
            partner = _reciprocal_partner(hits, source_hits)
            if partner is not None:
                support["status"] = "supported"
                support["supporting_id"] = partner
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


def _maximal_agreement_groups(graph, min_agreement):
    """Enumerate maximal eligible cliques using pivoted Bron–Kerbosch search."""
    groups = []
    remaining = set(graph)
    for vertex in sorted(graph):
        remaining.remove(vertex)
        neighbors = graph[vertex]
        pending = [((vertex,), neighbors & remaining, neighbors - remaining)]
        while pending:
            members, candidates, visited = pending.pop()
            if len(members) + len(candidates) < min_agreement:
                continue
            if not candidates and not visited:
                groups.append(tuple(sorted(members)))
                continue

            # Only vertices outside the pivot's neighborhood need a branch.
            pivot = max(candidates | visited, key=lambda node: len(candidates & graph[node]))
            for node in sorted(candidates - graph[pivot]):
                neighbors = graph[node]
                pending.append((members + (node,), candidates & neighbors, visited & neighbors))
                candidates.remove(node)
                visited.add(node)
    return sorted(groups)


def _symmetric_consensus(segmentations, combined, overlap_threshold, min_agreement):
    """Find mutual detections before resolving overlap between their original masks."""
    sources = [{} for source in segmentations]
    pairwise = {}
    graph = {}
    for left in range(len(segmentations) - 1):
        for right in range(left + 1, len(segmentations)):
            sources[left], sources[right], overlaps = compute_instance_overlaps(
                segmentations[left], segmentations[right],
            )
            pairwise[left, right] = overlaps
            left_hits = {}
            right_counts = {}
            for (left_id, right_id), pair in overlaps.items():
                relative = max(pair["fraction_A"], pair["fraction_B"])
                qualifies = relative >= overlap_threshold
                pair.update(relative_overlap=relative, qualifies=qualifies, reciprocal=False)
                if qualifies:
                    left_hits.setdefault(left_id, []).append(right_id)
                    right_counts[right_id] = right_counts.get(right_id, 0) + 1

            for left_id, hits in left_hits.items():
                right_id = _reciprocal_partner(hits, right_counts)
                if right_id is not None:
                    overlaps[left_id, right_id]["reciprocal"] = True
                    a, b = (left, left_id), (right, right_id)
                    graph.setdefault(a, set()).add(b)
                    graph.setdefault(b, set()).add(a)

    members_by_group = _maximal_agreement_groups(graph, min_agreement)
    membership = Counter(member for members in members_by_group for member in members)
    representatives = {}
    groups = []
    for members in members_by_group:
        shared = tuple(member for member in members if membership[member] > 1)
        group = {
            "members": members,
            "agreement_count": len(members),
            "shared_detections": shared,
            "representative": None,
            "output_id": None,
        }
        if shared:
            group["decision"] = "rejected_competing_groups"
            group["reason"] = "Original detections belong to multiple maximal eligible groups."
        else:
            source, label = members[0]
            group["representative"] = (source, label)
            representatives.setdefault(source, set()).add(label)
        groups.append(group)

    spatial, instance_count = _combine_by_priority(
        segmentations, combined, overlap_threshold, representatives,
    )
    reasons = {
        "accepted_unchanged": "No overlap with retained representatives.",
        "accepted_trimmed": "All positive overlaps are below threshold and unoccupied pixels remain.",
        "rejected_empty": "Retained representatives occupy the entire mask.",
        "rejected_high_overlap": "An overlap with a retained representative reaches the threshold.",
    }
    for group in groups:
        if group["representative"] is not None:
            source, label = group["representative"]
            group.update(spatial[source][label])
            group["reason"] = reasons[group["decision"]]

    insufficient = tuple(
        (source, label) for source, sizes in enumerate(sources)
        for label in sorted(sizes) if (source, label) not in membership
    )
    report = {
        "method": "consensus",
        "mode": "symmetric",
        "overlap_threshold": float(overlap_threshold),
        "min_agreement": int(min_agreement),
        "source_count": len(segmentations),
        "sources": sources,
        "pairwise": pairwise,
        "groups": groups,
        "insufficient_consensus": insufficient,
        "instance_count": instance_count,
        "fits_qlivecell_label_capacity": instance_count <= int(MAX_CELL_LABEL) + 1,
    }
    return combined, report


def combine_segmentations(segmentations, *, method="complementary", overlap_threshold,
                          mode=None, min_agreement=None):
    """Combine aligned instances by priority or by agreement.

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
        validates instances using agreement across independent sources.
    overlap_threshold : real
        Required finite threshold in [0, 1]. Relative overlap is
        intersection / min(instance sizes). In complementary mode, any
        positive pair reaching the threshold rejects the incoming mask.
        Below it, retain unoccupied pixels. In consensus, threshold-qualified
        positive pairs vote only when each partner is unique in that source.
    mode : str or None, optional
        "reference" (also selected by None) uses only the first input
        raster for candidate masks. "symmetric" admits mutually agreeing
        groups from any sources, rejects groups sharing a detection, and
        uses the highest-priority mask of each remaining group.
    min_agreement : int, optional
        Required for consensus. Minimum number of agreeing sources,
        including the reference in reference mode. Between 2 and the
        total source count, inclusive.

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

        Symmetric consensus records original instance sizes in "sources".
        "pairwise" maps each source-index pair to positive intersections
        keyed by the original instance IDs, with threshold and reciprocity
        flags. "groups" lists maximal eligible groups with their members,
        agreement counts, shared detections, final decisions and reasons.
        Groups free of competition record the representative (source index, ID)
        and the same spatial-decision fields as complementary
        segmentation. "insufficient_consensus" lists detections outside
        all eligible groups.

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
    Input arrays remain untouched. Reference consensus retains complete
    reference masks and counts votes independently. Symmetric consensus
    requires direct agreement between every pair in a group and resolves
    spatial overlap using the complementary rules. Trimming may disconnect
    a representative mask and all pieces keep its ID. A contained instance
    gives relative overlap one even if its partner is much larger.
    Symmetric consensus compares all source pairs. Exact maximal group
    enumeration can take exponential time and report space in the worst
    case as the number of sources increases.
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
        if mode not in (None, "reference", "symmetric"):
            raise ValueError("Consensus mode must be 'reference' or 'symmetric'.")
        if (isinstance(min_agreement, (bool, np.bool_))
                or not isinstance(min_agreement, Integral)
                or not 2 <= min_agreement <= len(segmentations)):
            raise ValueError("min_agreement must be an integer from 2 to the number of sources.")
    elif mode is not None or min_agreement is not None:
        raise TypeError("mode and min_agreement are only supported for consensus.")

    first = segmentations[0]
    dtype = np.uint32 if first.size <= np.iinfo(np.uint32).max else np.uint64
    combined = np.zeros(first.shape, dtype=dtype)
    if mode == "symmetric":
        return _symmetric_consensus(segmentations, combined, overlap_threshold, min_agreement)
    if method == "consensus":
        return _reference_consensus(segmentations, combined, overlap_threshold, min_agreement)
    sources, instance_count = _combine_by_priority(segmentations, combined, overlap_threshold)
    report = {
        "method": method,
        "overlap_threshold": float(overlap_threshold),
        "sources": sources,
        "instance_count": instance_count,
        "fits_qlivecell_label_capacity": instance_count <= int(MAX_CELL_LABEL) + 1,
    }
    return combined, report


def _combine_by_priority(segmentations, combined, overlap_threshold, representatives=None):
    """Write all instances, or only selected IDs, using the same spatial policy."""
    sources = []
    origins = [None]
    for source_index, source in enumerate(segmentations):
        selected = None if representatives is None else representatives.get(source_index, ())
        if selected is not None and not selected:
            sources.append({})
            continue
        source = np.asarray(source)
        retained_sizes, original_sizes, overlaps = compute_instance_overlaps(combined, source)
        instances = {}
        labels = sorted(original_sizes)
        for label in labels:
            if selected is not None and label not in selected:
                continue
            instances[label] = {
                "source_index": source_index,
                "original_id": label,
                "original_size": original_sizes[label],
                "shared_size": 0,
                "overlaps": [],
            }
        for (retained_id, label), pair in overlaps.items():
            if selected is not None and label not in selected:
                continue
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

        output_labels = {} if selected is None else dict.fromkeys(labels, 0)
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

    return sources, len(origins) - 1
