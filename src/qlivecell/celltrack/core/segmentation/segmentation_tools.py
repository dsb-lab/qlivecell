from collections import Counter
from functools import partial
from math import hypot

import numpy as np
from numba import njit, typeof
from numba.typed import List
from scipy.optimize import linear_sum_assignment

from ..tools.experiment_calibration import _manual_value
from ..tools.tools import printclear, printfancy


@njit
def label_per_z_jit(slices, labels):
    # Data re-structuring to correct possible alignment of contiguous cells along the z axis.
    Zlabel_l = []
    Zlabel_z = []
    for z in range(slices):
        for l in labels[z]:
            if l not in Zlabel_l:
                Zlabel_l.append(l)
                zlabelz = List([z])
                id = -1
                Zlabel_z.append(zlabelz)
            else:
                id = Zlabel_l.index(l)
                Zlabel_z[id].append(z)
    return Zlabel_l, Zlabel_z


def label_per_z(slices, labels):
    # Data re-structuring to correct possible alignment of contiguous cells along the z axis.
    Zlabel_l = []
    Zlabel_z = []
    for z in range(slices):
        for l in labels[z]:
            if l not in Zlabel_l:
                Zlabel_l.append(l)
                Zlabel_z.append([])
            id = Zlabel_l.index(l)
            Zlabel_z[id].append(z)
    return Zlabel_l, Zlabel_z


def nuclear_intensity_cell_z(stack, labels, Masks):
    Zlabel_l, Zlabel_z = label_per_z(stack.shape[0], labels)
    Zsignals = []
    for id, l in enumerate(Zlabel_l):
        # Compute nucleus intensity if num of z is greater than another threshold
        if len(Zlabel_z[id]) > 0:
            Zsignals.append([])
            for z in Zlabel_z[id]:
                id_l = labels[z].index(l)
                img = stack[z, :, :]  # /np.max(self.stack[z,:,:])
                mask = Masks[z][id_l]
                Zsignals[-1].append(np.sum(img[mask[:, 1], mask[:, 0]]))

    return Zsignals


def compute_overlap(relative, m1, m2):
    nrows, ncols = m1.shape
    dtype = {
        "names": ["f{}".format(i) for i in range(ncols)],
        "formats": ncols * [m1.dtype],
    }

    C = np.intersect1d(m1.view(dtype), m2.view(dtype))

    # This last bit is optional if you're okay with "C" being a structured array...
    cl = C.view(m1.dtype).reshape(-1, ncols)
    if relative:
        denominador = np.minimum(len(m1), len(m2))
        return 100 * len(cl) / denominador
    else:
        denominador = np.add(len(m1), len(m2))
        return 200 * len(cl) / denominador


def compute_planes_overlap(stack, labels, Masks, fullmat, relative):
    Zlabel_l, Zlabel_z = label_per_z(stack.shape[0], labels)
    Zoverlaps = []
    for c in range(len(Zlabel_l)):
        lab = Zlabel_l[c]
        Zoverlaps.append(np.zeros((len(Zlabel_z[c]), len(Zlabel_z[c]))))
        for i, z in enumerate(Zlabel_z[c]):
            lid_curr = labels[z].index(lab)
            mask_curr = Masks[z][lid_curr]
            if fullmat:
                zvec = Zlabel_z[c]
            else:
                zvec = Zlabel_z[c][0:i]
            for j, zz in enumerate(zvec):
                if zz != z:
                    lid_other = labels[zz].index(lab)
                    mask_other = Masks[zz][lid_other]
                    Zoverlaps[c][i, j] = compute_overlap(
                        relative, mask_curr, mask_other
                    )
    return Zoverlaps


def compute_overlap_measure(stack, labels, Masks, fullmat, relative, zneigh):
    """Average only the overlap entries consumed by each section's Z band."""
    Zlabel_l, Zlabel_z = label_per_z(stack.shape[0], labels)
    Zoverlaps_conv = []
    zero = np.float64(0.0)
    for lab, planes in zip(Zlabel_l, Zlabel_z):
        masks = [Masks[z][labels[z].index(lab)] for z in planes]
        # Full mode consumes a symmetric score twice. Keep it only until the later row.
        pending = {}
        Zoverlaps_conv.append([])
        for i, z in enumerate(planes):
            val = 0.0
            n = 0
            for j in range(np.maximum(i - zneigh, 0), np.minimum(i + zneigh + 1, len(planes))):
                if j == i:
                    continue
                overlap = zero
                if planes[j] != z and (fullmat or j < i):
                    overlap = pending.pop((i, j), None) if fullmat and j < i else None
                    if overlap is None:
                        overlap = np.float64(compute_overlap(relative, masks[i], masks[j]))
                        if fullmat and j > i and masks[i].dtype == masks[j].dtype:
                            pending[j, i] = overlap
                # The triangular matrix's future zero entries still count in the mean.
                val += overlap
                n += 1
            Zoverlaps_conv[-1].append(val / n if n else 0.0)
    return Zoverlaps_conv


def detect_cell_barriers(
    stack, labels, Masks, fullmat, relative, zneigh, overlap_th, near_th_cellbarriers
):
    Zsignals = nuclear_intensity_cell_z(stack, labels, Masks)
    Zoverlaps_conv = compute_overlap_measure(
        stack, labels, Masks, fullmat, relative, zneigh
    )

    cellbarriers = []
    for c in range(len(Zsignals)):
        cellbarriers.append([])
        intensity = np.array(Zsignals[c]) * np.array(Zoverlaps_conv[c])

        # Find data valleys and their corresponding idxs
        datavalleys = (
            np.r_[True, intensity[1:] < intensity[:-1]]
            & np.r_[intensity[:-1] < intensity[1:], True]
        )
        datavalleys_idx = np.arange(0, len(datavalleys))[datavalleys]

        # Find data peaks and their corresponding idxs
        datapeaks = (
            np.r_[True, intensity[1:] > intensity[:-1]]
            & np.r_[intensity[:-1] > intensity[1:], True]
        )
        datapeaks_idx = np.arange(0, len(datapeaks))[datapeaks]

        # For each local minima, apply conditions for it to be considered a cell barrier plane.
        # Zlevel_cbs_to_pop correspongs to the z plane at which there might be a cell barrier.
        for Zlevel_cb in datavalleys_idx:
            if Zlevel_cb == 0:
                pass
            elif Zlevel_cb == len(datavalleys) - 1:
                pass
            else:
                cellbarriers[-1].append(Zlevel_cb)

        keep_checking = True
        # remove a deltabarrier if the distance between two barriers is lower than a threshold.
        while keep_checking:
            keep_checking = False
            Zlevel_cbs_to_pop = []
            Zlevel_cbs_to_add = []
            for i, Zlevel_cb in enumerate(cellbarriers[-1][0:-1]):
                dif = cellbarriers[-1][i + 1] - Zlevel_cb

                if dif < near_th_cellbarriers:
                    if i not in Zlevel_cbs_to_pop:
                        Zlevel_cbs_to_pop.append(i)
                    if i + 1 not in Zlevel_cbs_to_pop:
                        Zlevel_cbs_to_pop.append(i + 1)
                    new_cb = (
                        np.argmax(intensity[Zlevel_cb : cellbarriers[-1][i + 1]])
                        + Zlevel_cb
                    )
                    Zlevel_cbs_to_add.append(new_cb)
                    intensity[Zlevel_cb : cellbarriers[-1][i + 1] + 1] = (
                        np.ones(len(intensity[Zlevel_cb : cellbarriers[-1][i + 1] + 1]))
                        * intensity[new_cb]
                    )
                    keep_checking = True

            Zlevel_cbs_to_pop.reverse()
            for i in Zlevel_cbs_to_pop:
                cellbarriers[-1].pop(i)
            for new_cb in Zlevel_cbs_to_add:
                cellbarriers[-1].append(new_cb)
            cellbarriers[-1].sort()

        Zlevel_cbs_to_pop = []
        for i, Zlevel_cb in enumerate(cellbarriers[-1]):
            peaks_right = datapeaks_idx[datapeaks_idx > Zlevel_cb]
            peaks_left = datapeaks_idx[datapeaks_idx < Zlevel_cb]

            if len(peaks_left) == 0 or len(peaks_right) == 0:
                Zlevel_cbs_to_pop.append(i)
                continue

            closest_peak_right_idx = peaks_right.min()
            closest_peak_left_idx = peaks_left.max()
            inten_peak1 = intensity[closest_peak_left_idx]
            inten_peak2 = intensity[closest_peak_right_idx]
            inten_peak = np.minimum(inten_peak1, inten_peak2)
            inten_cb = intensity[Zlevel_cb]
            if (
                inten_peak - inten_cb
            ) / inten_peak < overlap_th:  # 0.2 threshold of relative height of the valley to the peak
                Zlevel_cbs_to_pop.append(i)

        Zlevel_cbs_to_pop.reverse()
        for i in Zlevel_cbs_to_pop:
            cellbarriers[-1].pop(i)
    return cellbarriers


def separate_concatenated_cells(stack, labels, Outlines, Masks, conc3D_args, *, removed_sections=None):
    fullmat = conc3D_args["use_full_matrix_to_compute_overlap"]
    relative = conc3D_args["relative_overlap"]
    zneigh = conc3D_args["z_neighborhood"]
    overlap_th = conc3D_args["overlap_gradient_th"]
    near_th_cellbarriers = conc3D_args["near_th_cellbarriers"]

    Zlabel_l, Zlabel_z = label_per_z(stack.shape[0], labels)
    cellbarriers = detect_cell_barriers(
        stack,
        labels,
        Masks,
        fullmat,
        relative,
        zneigh,
        overlap_th,
        near_th_cellbarriers,
    )
    if removed_sections is None:
        _remove_barrier_sections(labels, Outlines, Masks, Zlabel_l, Zlabel_z, cellbarriers)
    else:
        _remove_barrier_sections(labels, Outlines, Masks, Zlabel_l, Zlabel_z, cellbarriers, removed_sections)


def _remove_barrier_sections(labels, Outlines, Masks, Zlabel_l, Zlabel_z, cellbarriers, removed_sections=None):
    """Remove detected sections from the three aligned per-plane lists in place."""
    zids_remove = []
    labs_remove = []
    for c, cbs in enumerate(cellbarriers):
        if len(cbs) != 0:
            for cb in cbs:
                zlevel = Zlabel_z[c][cb]
                label = Zlabel_l[c]
                zids_remove.append(zlevel)
                labs_remove.append(label)
                if removed_sections is not None:
                    index = labels[zlevel].index(label)
                    anchors = []
                    for z in (zlevel - 1, zlevel + 1):
                        anchor = None
                        if 0 <= z < len(labels) and label in labels[z]:
                            anchor = (z, id(Masks[z][labels[z].index(label)]))
                        anchors.append(anchor)
                    removed_sections.append((zlevel, Masks[zlevel][index], Outlines[zlevel][index], *anchors))
    for i, z in enumerate(zids_remove):
        lid = labels[z].index(labs_remove[i])
        labels[z].pop(lid)
        Outlines[z].pop(lid)
        Masks[z].pop(lid)


def _geometric_section_centroid(mask):
    return np.mean(mask[:, 1]), np.mean(mask[:, 0])


def _restore_barrier_sections(labels, Outlines, Masks, removed_sections, lateral_scale):
    """Resolve proposals against the final association before restoring any section."""
    # Active masks and recorded removals retain the original mask objects across passes.
    sections = {(z, id(mask)): (label, mask) for z, plane in enumerate(Masks)
                for label, mask in zip(labels[z], plane)}
    y_scale, x_scale = lateral_scale
    proposals = []
    for z, mask, outline, below, above in removed_sections:
        if below not in sections or above not in sections:
            continue
        left_label, left_mask = sections[below]
        right_label, right_mask = sections[above]
        if left_label == right_label:
            continue
        y, x = _geometric_section_centroid(mask)
        left_y, left_x = _geometric_section_centroid(left_mask)
        right_y, right_x = _geometric_section_centroid(right_mask)
        left_distance = hypot((left_y - y) * y_scale, (left_x - x) * x_scale)
        right_distance = hypot((right_y - y) * y_scale, (right_x - x) * x_scale)
        if left_distance == right_distance:
            continue
        receiver = left_label if left_distance < right_distance else right_label
        if receiver not in labels[z]:
            proposals.append((z, receiver, mask, outline))

    targets = Counter((z, label) for z, label, _, _ in proposals)
    for z, label, mask, outline in proposals:
        if targets[z, label] == 1:
            labels[z].append(label)
            Masks[z].append(mask)
            Outlines[z].append(outline)


def extract_cell_centers(stack, Outlines, Masks, *, centroid_method="weighted"):
    # Function for extracting the cell centers for the masks of a given embryo.
    # By default, the positional centroid is weighted by the intensity of each point.
    # It returns list of similar shape as Outlines and Masks.
    centersi = []
    centersj = []

    # Loop over each z-level
    for z, outlines in enumerate(Outlines):
        # Current xy plane with the intensity of fluorescence
        img = stack[z, :, :]

        # Append an empty list for the current z-level. We will push here the i and j coordinates of each cell.
        centersi.append([])
        centersj.append([])

        # Loop over all the cells detected in this level
        for cell, outline in enumerate(outlines):
            # x and y coordinates of the centroid.
            mask = Masks[z][cell]
            if centroid_method == "geometric":
                xs, ys = _geometric_section_centroid(mask)
            else:
                weights = img[mask[:, 1], mask[:, 0]]
                try:
                    xs = np.average(mask[:, 1], weights=weights)
                    ys = np.average(mask[:, 0], weights=weights)
                except ZeroDivisionError:
                    if len(mask) == 0:
                        raise
                    xs, ys = _geometric_section_centroid(mask)
            centersi[z].append(xs)
            centersj[z].append(ys)

    return centersi, centersj


def compute_distances_with_pre_post_z(
    stack, Outlines, Masks, distance_th, lateral_scale, *, centroid_method="weighted"
):
    centersi, centersj = extract_cell_centers(stack, Outlines, Masks, centroid_method=centroid_method)
    slices = stack.shape[0]
    y_scale, x_scale = lateral_scale
    distances_idx = []
    distances_val = []
    for z in range(slices):
        distances_idx.append([])
        distances_val.append([])
        for cell in range(len(centersi[z])):
            distances_idx[z].append([])
            distances_val[z].append([])
            y, x = centersi[z][cell], centersj[z][cell]
            distances_idx[z][cell].append([])
            distances_idx[z][cell].append([])
            distances_val[z][cell].append([])
            distances_val[z][cell].append([])
            if z > 0:
                # Subtract native coordinates first to keep the cutoff independent of the origin.
                for cellpre, _ in enumerate(centersi[z - 1]):
                    dy = (y - centersi[z - 1][cellpre]) * y_scale
                    dx = (x - centersj[z - 1][cellpre]) * x_scale
                    dist = hypot(dx, dy)
                    if dist < distance_th:
                        distances_idx[z][cell][0].append(cellpre)
                        distances_val[z][cell][0].append(dist)
            if z < slices - 1:
                for cellpost, _ in enumerate(centersi[z + 1]):
                    dy = (y - centersi[z + 1][cellpost]) * y_scale
                    dx = (x - centersj[z + 1][cellpost]) * x_scale
                    dist = hypot(dx, dy)
                    if dist < distance_th:
                        distances_idx[z][cell][1].append(cellpost)
                        distances_val[z][cell][1].append(dist)
    return distances_idx, distances_val


def remove_short_cells(stack, labels, Outlines, Masks, min_cell_planes):
    Zlabel_l, Zlabel_z = label_per_z(stack.shape[0], labels)
    labels_to_remove = []
    for id, l in enumerate(Zlabel_l):
        if (
            len(Zlabel_z[id]) < min_cell_planes
        ):  # Threshold for how many planes a cell has to be to be considered
            labels_to_remove.append(l)
    for z, labs in enumerate(labels):
        for l in labels_to_remove:
            if l in labs:
                id_l = labs.index(l)
                labels[z].pop(id_l)
                Outlines[z].pop(id_l)
                Masks[z].pop(id_l)


def assign_labels(stack, Outlines, Masks, distance_th, lateral_scale, *, centroid_method="weighted"):
    distances_idx, distances_val = compute_distances_with_pre_post_z(
        stack, Outlines, Masks, distance_th, lateral_scale, centroid_method=centroid_method
    )

    slices = stack.shape[0]
    labels = []
    last_label = -1

    for z in range(slices):
        labels.append([])

        for cell in range(len(Outlines[z])):
            previous_distances = distances_val[z][cell][0]

            if len(previous_distances) == 0:
                last_label += 1
                label = last_label

            else:
                closest = np.argmin(previous_distances)
                previous_cell = distances_idx[z][cell][0][closest]
                label = labels[z - 1][previous_cell]

                if label in labels[z]:
                    other = labels[z].index(label)
                    last_label += 1

                    # Keep the closer section on the inherited label
                    if previous_distances[closest] < min(distances_val[z][other][0]):
                        labels[z][other] = last_label
                    else:
                        label = last_label

            labels[z].append(label)

    return labels

def assign_labels_direct(Outlines):
    labels = []
    label=None
    for z in range(len(Outlines)):
        labels.append([])
        for cell, outline in enumerate(Outlines[z]):
            if label == None:
                label = 0
            else:
                label = label + 1
            labels[z].append(label)
    return labels

def _encode_section_pixels(plane, width):
    """Index native foreground pixels by their section in one plane."""
    areas = np.array([len(mask) for mask in plane], dtype=np.intp)
    owners = np.repeat(np.arange(len(plane)), areas)
    pixels = np.empty(0, dtype=np.int64)
    if plane:
        pixels = np.concatenate([mask[:, 1].astype(np.int64) * width + mask[:, 0] for mask in plane])
    return pixels, owners, areas


def _projected_section_intersections(previous, current):
    """Count the positive intersections between sections on adjacent native planes."""
    previous_pixels, previous_owners, _ = previous
    pixels, owners, areas = current
    _, previous_indices, current_indices = np.intersect1d(
        previous_pixels, pixels, assume_unique=True, return_indices=True
    )
    # Count intersecting section pairs without sorting a two-column pixel table.
    width_ids = np.uint64(len(areas))
    pixel_pairs = previous_owners[previous_indices].astype(np.uint64) * width_ids
    pixel_pairs += owners[current_indices].astype(np.uint64)
    pairs, intersection = np.unique(pixel_pairs, return_counts=True)
    before = (pairs // width_ids).astype(np.intp)
    after = (pairs % width_ids).astype(np.intp)
    return before, after, intersection


def assign_labels_reciprocal_overlap(stack, Outlines, Masks, *, overlap_metric, overlap_threshold):
    """Link disjoint native sections using unique reciprocal projected overlaps."""
    width = stack.shape[2]
    labels = []
    last_label = -1
    previous = _encode_section_pixels([], width)

    for plane in Masks:
        current = _encode_section_pixels(plane, width)
        pixels, _, areas = current
        previous_pixels, _, previous_areas = previous
        predecessors = np.full(len(plane), -1, dtype=np.intp)
        if previous_pixels.size and pixels.size:
            before, after, intersection = _projected_section_intersections(previous, current)
            if overlap_metric == "iou":
                denominator = previous_areas[before] + areas[after] - intersection
            else:
                denominator = np.minimum(previous_areas[before], areas[after])
            scores = intersection / denominator

            best_before = np.zeros(len(previous_areas))
            best_after = np.zeros(len(areas))
            np.maximum.at(best_before, before, scores)
            np.maximum.at(best_after, after, scores)
            preferred_before = scores == best_before[before]
            preferred_after = scores == best_after[after]
            before_ties = np.bincount(before[preferred_before], minlength=len(previous_areas))
            after_ties = np.bincount(after[preferred_after], minlength=len(areas))
            reciprocal = (preferred_before & preferred_after & (before_ties[before] == 1)
                          & (after_ties[after] == 1) & (scores >= overlap_threshold))
            predecessors[after[reciprocal]] = before[reciprocal]

        plane_labels = []
        for predecessor in predecessors:
            if predecessor == -1:
                last_label += 1
                plane_labels.append(last_label)
            else:
                plane_labels.append(labels[-1][predecessor])
        labels.append(plane_labels)
        previous = current
    return labels


def _fill_hybrid_scores(scores, previous_centers, centers, distance_th, lateral_scale, distance_weight, overlaps):
    """Fill one adjacent-plane score matrix with distance and projected Dice evidence."""
    for i, center in enumerate(previous_centers):
        deltas = (centers - center) * lateral_scale
        distances = np.hypot(deltas[:, 0], deltas[:, 1])
        scores[i] = -1.
        inside = distances < distance_th
        scores[i, inside] = distance_weight * (1. - distances[inside] / distance_th)

    before, after, dice = overlaps
    inside = scores[before, after] >= 0
    scores[before[inside], after[inside]] += (1. - distance_weight) * dice[inside]


def assign_labels_hybrid_hungarian(stack, Outlines, Masks, distance_th, lateral_scale, *,
                                   centroid_method, distance_weight, score_threshold):
    """Maximize total hybrid score surplus while permitting unmatched sections."""
    center_y, center_x = extract_cell_centers(stack, Outlines, Masks, centroid_method=centroid_method)
    centers = [np.column_stack((y, x)) for y, x in zip(center_y, center_x)]
    labels = []
    last_label = -1
    width = stack.shape[2]
    previous = _encode_section_pixels([], width)

    for z, plane in enumerate(Masks):
        current = _encode_section_pixels(plane, width)
        n, m = len(previous[2]), len(plane)
        predecessors = np.full(m, -1, dtype=np.intp)
        if n and m:
            before, after, intersection = _projected_section_intersections(previous, current)
            dice = 2. * intersection / (previous[2][before] + current[2][after])
            # The dummy rows and columns retain zero utility for leaving sections unmatched.
            utility = np.zeros((n + m, n + m))
            scores = utility[:n, :m]
            _fill_hybrid_scores(scores, centers[z - 1], centers[z], distance_th, lateral_scale,
                                distance_weight, (before, after, dice))
            scores -= score_threshold
            scores[scores <= 0] = -1.
            rows, columns = linear_sum_assignment(utility, maximize=True)
            real = (rows < n) & (columns < m)
            rows, columns = rows[real], columns[real]
            accepted = scores[rows, columns] > 0
            predecessors[columns[accepted]] = rows[accepted]

        plane_labels = []
        for predecessor in predecessors:
            if predecessor == -1:
                last_label += 1
                plane_labels.append(last_label)
            else:
                plane_labels.append(labels[-1][predecessor])
        labels.append(plane_labels)
        previous = current
    return labels


def _barrier_lateral_scale(conc3D_args, voxel_size):
    if (not conc3D_args.get("do_3Dconcatenation", True)
            or conc3D_args.get("correction_method", "valley") is None
            or conc3D_args.get("barrier_section_policy") != "closest"):
        return None
    if voxel_size is None or len(voxel_size) != 3 or None in voxel_size[1:]:
        raise ValueError('barrier_section_policy="closest" requires calibrated native Y and X pixel sizes.')
    return tuple(_manual_value(value, f'barrier_section_policy="closest" native {axis} pixel size')
                 for axis, value in zip("YX", voxel_size[1:]))


def concatenate_to_3D(stack, Outlines, Masks, conc3D_args, distance_th, lateral_scale, *, voxel_size=None):
    association_method = conc3D_args.get("association_method")
    if association_method == "hybrid_hungarian":
        associate_sections = partial(
            assign_labels_hybrid_hungarian, distance_th=distance_th, lateral_scale=lateral_scale,
            centroid_method=conc3D_args["centroid_method"], distance_weight=conc3D_args["hybrid_distance_weight"],
            score_threshold=conc3D_args["hybrid_score_threshold"],
        )
    elif association_method == "reciprocal_overlap":
        associate_sections = partial(
            assign_labels_reciprocal_overlap, overlap_metric=conc3D_args["overlap_metric"],
            overlap_threshold=conc3D_args["overlap_threshold"],
        )
    else:
        centroid_method = conc3D_args.get("centroid_method", "weighted")
        associate_sections = partial(
            assign_labels, distance_th=distance_th, lateral_scale=lateral_scale, centroid_method=centroid_method
        )
    restoration_scale = _barrier_lateral_scale(conc3D_args, voxel_size)
    return _concatenate_sections(stack, Outlines, Masks, conc3D_args, associate_sections, restoration_scale)


def _concatenate_sections(stack, Outlines, Masks, conc3D_args, associate_sections, restoration_scale=None):
    """Rebuild section labels after each correction and filter only final groups."""
    printfancy("")
    correct = separate_concatenated_cells
    removed_sections = None
    if restoration_scale is not None:
        removed_sections = []
        correct = partial(correct, removed_sections=removed_sections)
    if conc3D_args.get("correction_method", "valley") is not None:
        correction_passes = conc3D_args.get("correction_passes", 2)
        for pass_number in range(1, correction_passes + 1):
            printfancy(f"running concatenation correction... ({pass_number}/{correction_passes})")
            labels = associate_sections(stack, Outlines, Masks)
            correct(stack, labels, Outlines, Masks, conc3D_args)

            printclear()
            printfancy(f"concatenation correction completed ({pass_number}/{correction_passes})")
            printclear()

    printfancy("running short cell removal...")
    labels = associate_sections(stack, Outlines, Masks)
    if removed_sections:
        _restore_barrier_sections(labels, Outlines, Masks, removed_sections, restoration_scale)
    remove_short_cells(stack, labels, Outlines, Masks, conc3D_args["min_cell_planes"])

    printclear()
    printfancy("short cell removal completed")
    printclear()

    return labels

def dont_concatenate_to_3D(Outlines):
    labels = assign_labels_direct(Outlines)
    return labels

def check3Dmethod(method):
    return True if "3D" in method else False

