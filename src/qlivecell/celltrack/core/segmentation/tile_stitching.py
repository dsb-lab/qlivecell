"""Reconcile identities among aligned tile predictions on one working grid."""

from itertools import combinations
from math import prod
from numbers import Integral, Real

import numpy as np

from .overlap import _check_dtype, compute_instance_overlaps


def _tile_region(region, shape, name):
    """Validate and normalize finite half-open region slices."""
    if not isinstance(region, (tuple, list)) or len(region) != len(shape):
        raise ValueError(f"{name} must contain one slice per spatial axis.")
    bounds = []
    for part, length in zip(region, shape):
        if not isinstance(part, slice):
            raise ValueError(f"{name} requires contiguous half-open slices.")
        step = part.step
        if step is not None and (
            not isinstance(step, Integral) or isinstance(step, (bool, np.bool_)) or step != 1
        ):
            raise ValueError(f"{name} requires contiguous half-open slices.")
        start, stop = part.start, part.stop
        if any(not isinstance(value, Integral) or isinstance(value, (bool, np.bool_))
               for value in (start, stop)) or not 0 <= start < stop <= length:
            raise ValueError(f"{name} has an invalid or out-of-bounds interval.")
        bounds.append(slice(int(start), int(stop)))
    return tuple(bounds)


def _shared_tile_links(a, b, overlaps, min_intersection, threshold, margin):
    """Return unique reciprocal links for one tile pair."""
    choices = {}
    for (label_a, label_b), evidence in overlaps.items():
        if evidence["intersection"] >= min_intersection:
            score = evidence["iou"]
            choices.setdefault((a, label_a), []).append(score)
            choices.setdefault((b, label_b), []).append(score)
    for scores in choices.values():
        scores.sort(reverse=True)

    for (label_a, label_b), evidence in overlaps.items():
        score = evidence["iou"]
        if evidence["intersection"] < min_intersection or score < threshold:
            continue
        first, second = (a, label_a), (b, label_b)
        scores_a, scores_b = choices[first], choices[second]
        if all(score == scores[0] and (
            len(scores) == 1 or (score > scores[1] and score >= scores[1] + margin)
        ) for scores in (scores_a, scores_b)):
            yield score, first, second


def _merge_tile_links(roots, members, links, visible):
    """Merge stronger compatible groups first and evaluate tied scores together."""
    for score in sorted(links, reverse=True):
        neighbors = {}
        for first, second in links[score]:
            a, b = roots[first], roots[second]
            if a != b:
                neighbors.setdefault(a, set()).add(b)
                neighbors.setdefault(b, set()).add(a)

        pending = set(neighbors)
        while pending:
            root = pending.pop()
            group = [root]
            for member in group:
                adjacent = neighbors[member] & pending
                pending.difference_update(adjacent)
                group.extend(adjacent)

            detections = sorted(vertex for member in group for vertex in members[member])
            if len({tile for tile, _ in detections}) != len(detections):
                continue
            for (i, label_i), (j, label_j) in combinations(detections, 2):
                windows = visible.get((i, j))
                if (windows is not None and label_i in windows[0] and label_j in windows[1]
                        and (label_i, label_j) not in windows[2]):
                    break
            else:
                parent = min(group)
                for member in group:
                    del members[member]
                members[parent] = detections
                for detection in detections:
                    roots[detection] = parent


def _tile_raster(raster, read):
    """Validate labels against their aligned read box."""
    if not isinstance(raster, np.ndarray) or np.ma.isMaskedArray(raster):
        raise TypeError("Tile labels must be NumPy arrays without masks.")
    raster = np.asarray(raster)
    _check_dtype(raster.dtype)
    if raster.shape != tuple(r.stop - r.start for r in read):
        raise ValueError("Tile labels must match the read region shape.")
    if raster.dtype.kind == "i" and raster.min() < 0:
        raise ValueError("Tile labels must be nonnegative.")
    return raster


def _tile_schedule(shape, regions):
    """List earlier intersecting reads and the last use of each prediction."""
    total_owned = sum(prod(s.stop - s.start for s in core) for _, core, _ in regions)
    if total_owned != prod(shape):
        raise ValueError("Owner cores must cover the entire grid exactly once.")
    previous = [[] for _ in regions]
    last_use = [-1] * len(regions)
    for i, j in combinations(range(len(regions)), 2):
        read_i, core_i, _ = regions[i]
        read_j, core_j, _ = regions[j]
        if all(a.start < b.stop and b.start < a.stop for a, b in zip(core_i, core_j)):
            raise ValueError("Owner cores must cover the entire grid exactly once.")
        if all(a.start < b.stop and b.start < a.stop for a, b in zip(read_i, read_j)):
            previous[j].append(i)
            last_use[i] = j
    return previous, last_use


def _tile_overlap(read_i, raster_i, read_j, raster_j):
    """Compare the exact common window while keeping read views local."""
    common = [(max(a.start, b.start), min(a.stop, b.stop)) for a, b in zip(read_i, read_j)]
    left = tuple(slice(s - r.start, t - r.start) for (s, t), r in zip(common, read_i))
    right = tuple(slice(s - r.start, t - r.start) for (s, t), r in zip(common, read_j))
    return compute_instance_overlaps(raster_i[left], raster_j[right])


def _stitch_tile_instances(shape, tiles, *, overlap_threshold, min_intersection, ambiguity_margin, regions=None):
    """Stitch tile-local YX or ZYX instance labels on an aligned working grid.

    Parameters
    ----------
    shape : sequence of int
        Positive dimensions of the complete YX or ZYX result.
    tiles : iterable
        Each record is (read_region, core, labels). Both regions are tuples
        of explicit half-open slices in working-grid coordinates. Labels
        are a nonnegative integer raster on the read region. Zero denotes
        background and input IDs are local to each tile. When regions are
        supplied by the fixed-grid planner, tiles yields just the rasters.
    regions : sequence, optional
        Internal fixed-grid plan in canonical order, with (read, core,
        read-local core) slices for each raster.
    overlap_threshold : float
        Inclusive minimum shared-window IoU in [0, 1].
    min_intersection : int
        Positive minimum shared pixels or voxels required for a link or
        runner-up in a tile pair.
    ambiguity_margin : float
        Minimum IoU lead over the runner-up in [0, 1]. Exact ties always
        abstain. A runner-up can be below the overlap threshold.

    Returns
    -------
    numpy.ndarray
        A new uint32 raster with compact object IDs. Foreground is exactly
        the union of foreground inside owner cores. Cores are visited by
        increasing starting coordinate and IDs are assigned by first
        appearance within each core in C order.

    Notes
    -----
    Both linked instances must own at least one pixel or voxel. Halo-only
    detections can be competitors. Equal-score links form a single batch
    and a conflicting batch component is left separate. A group cannot
    contain two IDs from one tile or two mutually visible IDs with zero
    intersection inside their common window.
    """
    if not isinstance(shape, (tuple, list, np.ndarray)):
        raise ValueError("shape must have two (YX) or three (ZYX) positive integer lengths.")
    if isinstance(shape, np.ndarray) and shape.ndim != 1:
        raise ValueError("shape must have two (YX) or three (ZYX) positive integer lengths.")
    if len(shape) not in (2, 3) or any(
        not isinstance(size, Integral) or isinstance(size, (bool, np.bool_)) or size < 1
        for size in shape
    ):
        raise ValueError("shape must have two (YX) or three (ZYX) positive integer lengths.")
    shape = tuple(int(size) for size in shape)
    if (not isinstance(min_intersection, Integral) or isinstance(min_intersection, (bool, np.bool_))
            or min_intersection < 1):
        raise ValueError("min_intersection must be a positive integer.")
    min_intersection = int(min_intersection)
    for name, value in (("overlap_threshold", overlap_threshold), ("ambiguity_margin", ambiguity_margin)):
        if (not isinstance(value, Real) or isinstance(value, (bool, np.bool_))
                or not 0 <= value <= 1):
            raise ValueError(f"{name} must be a finite real number in [0, 1].")
    threshold, margin = float(overlap_threshold), float(ambiguity_margin)

    planned = regions is not None
    if not planned:
        records = []
        for read, core, raster in tiles:
            read = _tile_region(read, shape, "read region")
            core = _tile_region(core, shape, "owner core")
            if any(o.start < r.start or o.stop > r.stop for r, o in zip(read, core)):
                raise ValueError("Each owner core must lie inside its read region.")
            local = tuple(slice(o.start - r.start, o.stop - r.start) for r, o in zip(read, core))
            records.append((read, core, local, _tile_raster(raster, read)))
        records.sort(key=lambda tile: tuple(part.start for part in tile[1]))
        regions = [record[:3] for record in records]
        tiles = (record[3] for record in records)

    previous, last_use = _tile_schedule(shape, regions)
    result = np.empty(shape, dtype=np.uint32)
    buffer_size = 64 * 1024
    capacity = np.iinfo(np.uint32).max
    roots, members = {}, {}
    labels_by_core = []
    pending = {}
    links_by_pair, visible = {}, {}
    predictions = iter(tiles)
    sentinel = object()
    for j, (read, core, local) in enumerate(regions):
        # Keep the yielded array out of a zip/enumerate tuple that could hold
        # it across the next model call even after we have released our slot.
        raster = next(predictions, sentinel)
        if raster is sentinel:
            raise ValueError("Each planned tile must supply one prediction.")
        if planned:
            raster = _tile_raster(raster, read)
        ids, first = np.unique(raster[local], return_index=True)
        labels_by_core.append((ids, first))
        if len(ids) - 1 > capacity:
            raise OverflowError("Stitched instance count exceeds the uint32 label capacity.")
        if len(ids) > 1:
            with np.nditer(
                (raster[local], result[core]), flags=["external_loop", "buffered"], order="C",
                op_flags=[["readonly"], ["writeonly"]], buffersize=buffer_size,
            ) as blocks:
                for labels, provisional in blocks:
                    provisional[:] = np.searchsorted(ids, labels)
            del blocks, labels, provisional

        for label in ids:
            if label:
                vertex = (j, int(label))
                roots[vertex] = vertex
                members[vertex] = [vertex]
        for i in previous[j]:
            sizes_a, sizes_b, overlaps = _tile_overlap(regions[i][0], pending[i], read, raster)
            if sizes_a and sizes_b:
                visible[i, j] = (set(sizes_a), set(sizes_b), set(overlaps))
            accepted = [link for link in _shared_tile_links(
                i, j, overlaps, min_intersection, threshold, margin,
            ) if link[1] in roots and link[2] in roots]
            if accepted:
                links_by_pair[i, j] = accepted
            if last_use[i] == j:
                del pending[i]
        if last_use[j] != -1:
            pending[j] = raster
        del raster
    if next(predictions, sentinel) is not sentinel:
        raise ValueError("Each planned tile must supply one prediction.")

    # Preserve the integrated pair order for the complete reconciliation evidence.
    links = {}
    for pair in sorted(links_by_pair):
        for score, first, second in links_by_pair.pop(pair):
            links.setdefault(score, []).append((first, second))
    visible = dict(sorted(visible.items()))
    _merge_tile_links(roots, members, links, visible)
    if len(members) > capacity:
        raise OverflowError("Stitched instance count exceeds the uint32 label capacity.")
    del members, links, visible

    assigned = {}
    for tile, ((_, core, _), (ids, first)) in enumerate(zip(regions, labels_by_core)):
        compact = np.zeros(len(ids), dtype=np.uint32)
        for index in np.argsort(first):
            if ids[index]:
                root = roots[(tile, int(ids[index]))]
                compact[index] = assigned.setdefault(root, len(assigned) + 1)
        owner = result[core]
        if len(ids) == 1:
            owner.fill(compact[0])
            continue
        with np.nditer(
            owner, flags=["external_loop", "buffered"], order="C",
            op_flags=["readwrite"], buffersize=buffer_size,
        ) as blocks:
            for provisional in blocks:
                provisional[:] = compact[provisional]
    return result
