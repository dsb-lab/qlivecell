"""Explicit morphology of individual native instance masks."""
from math import ceil, prod

import numpy as np
from scipy import ndimage as ndi

from ._geometry import add_claims, inside_distance, outside_distance, ownership_buffer, padded_box, radius_value
from ._labels import distances, instance_boxes, labels_array, validate_connectivity


def _fill_holes(original, mask, structure, max_size, sample_size):
    cavities, count = ndi.label(~mask, structure)
    if not count:
        return mask
    sizes = np.bincount(cavities.ravel())
    fill = sizes * sample_size <= max_size
    fill[0] = False
    for axis in range(mask.ndim):
        fill[np.take(cavities, (0, -1), axis=axis)] = False
    # Protect the whole cavity if any independent foreground occupies it.
    fill[cavities[(original != 0) & ~mask]] = False
    return mask | fill[cavities]


def _close_mask(mask, spacing, radius):
    # Closing is defined on a zero-extended acquisition, then clipped back
    # to the acquired grid. The dilation may extend outside it temporarily.
    try:
        padding = tuple(ceil(radius / step) + 1 for step in spacing)
    except OverflowError as error:
        raise ValueError("radius and spacing exceed the usable closing extent.") from error
    if prod(length + 2 * extra for length, extra in zip(mask.shape, padding)) > np.iinfo(np.intp).max:
        raise ValueError("The closing domain exceeds the platform array size.")
    padded = np.pad(mask, tuple((extra, extra) for extra in padding))
    dilated = outside_distance(padded, spacing) <= radius
    crop = tuple(slice(extra, -extra) for extra in padding)
    # The padding extends past the dilation, so its boundary is background.
    closed = ndi.distance_transform_edt(dilated, sampling=spacing) > radius
    return closed[crop]


def morph_instances(labels, operation, *, spacing=None, radius=None, min_size=None,
                    max_hole_size=None, connectivity=None, ownership="conservative", on_empty="remove"):
    """Apply one explicit mask operation, preserving original instance IDs.

    Radius operations use closed physical balls on sample centers. Component
    and hole size limits use sample counts or calibrated area/volume. See the
    analysis API reference for border, ownership and disappearance policies.
    """
    labels = labels_array(labels)
    spacing = distances(spacing, labels.shape)
    radial = operation in ("erosion", "dilation", "opening", "closing")
    additive = operation in ("dilation", "closing", "fill_holes")
    components = operation in ("remove_fragments", "largest_component")
    if not (radial or additive or components):
        raise ValueError("Unknown instance morphology operation.")
    if radial:
        radius = radius_value(radius, "radius")
    elif radius is not None:
        raise ValueError("radius applies only to erosion, dilation, opening and closing.")
    if operation == "remove_fragments":
        min_size = radius_value(min_size, "min_size")
    elif min_size is not None:
        raise ValueError("min_size applies only to remove_fragments.")
    if operation == "fill_holes":
        max_hole_size = radius_value(max_hole_size, "max_hole_size")
    elif max_hole_size is not None:
        raise ValueError("max_hole_size applies only to fill_holes.")
    if connectivity is None:
        connectivity = labels.ndim if operation == "fill_holes" else 1
    connectivity = validate_connectivity(connectivity, labels.ndim)
    if on_empty not in ("remove", "keep", "raise"):
        raise ValueError("on_empty must be 'remove', 'keep' or 'raise'.")
    if ownership not in ("conservative", "nearest"):
        raise ValueError("ownership must be 'conservative' or 'nearest'.")
    if radial and radius == 0:
        return labels.copy()

    sample_size = prod(spacing)
    structure = ndi.generate_binary_structure(labels.ndim, connectivity)
    output = np.zeros_like(labels)
    state = None
    for label, box in instance_boxes(labels):
        if operation in ("dilation", "closing"):
            box = padded_box(box, labels.shape, spacing, radius)
        original = labels[box]
        mask = original == label
        distance = None
        if operation == "erosion":
            modified = mask & (inside_distance(mask, spacing) > radius)
        elif operation == "dilation":
            distance = outside_distance(mask, spacing)
            modified = distance <= radius
        elif operation == "opening":
            eroded = mask & (inside_distance(mask, spacing) > radius)
            modified = mask & (outside_distance(eroded, spacing) <= radius) if eroded.any() else eroded
        elif operation == "closing":
            modified = _close_mask(mask, spacing, radius)
        elif operation == "fill_holes":
            modified = _fill_holes(original, mask, structure, max_hole_size, sample_size)
        else:
            fragments, _ = ndi.label(mask, structure)
            sizes = np.bincount(fragments.ravel())
            sizes[0] = 0
            if operation == "largest_component":
                # SciPy's component order is scan order, including ties.
                modified = fragments == (sizes[1:].argmax() + 1)
            else:
                retained = sizes * sample_size >= min_size
                retained[0] = False
                modified = retained[fragments]

        if not modified.any():
            if on_empty == "keep":
                modified = mask
            elif on_empty == "raise":
                raise ValueError(f"{operation} would remove instance {label}.")
        result = output[box]
        result[modified & mask] = label
        if additive:
            eligible = modified & (original == 0)
            if eligible.any():
                if state is None:
                    state = ownership_buffer(labels.shape, ownership)
                if ownership == "nearest" and distance is None:
                    distance = outside_distance(mask, spacing)
                add_claims(result, state[box], eligible, label, distance)
    return output
