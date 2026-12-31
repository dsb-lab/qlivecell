"""One-to-one labelled regions derived from native masks."""
import numpy as np
from scipy import ndimage as ndi

from ._geometry import add_claims, inside_distance, outside_distance, ownership_buffer, padded_box, radius_value
from ._labels import distances, instance_boxes, labels_array


def inner_regions(labels, radius, *, spacing=None, mode="ring"):
    """Generate an interior band (ring/shell) or the remaining eroded core."""
    labels = labels_array(labels)
    spacing = distances(spacing, labels.shape)
    radius = radius_value(radius, "radius")
    if mode not in ("ring", "core"):
        raise ValueError("mode must be 'ring' or 'core'.")
    output = np.zeros_like(labels)
    for label, box in instance_boxes(labels):
        mask = labels[box] == label
        distance = inside_distance(mask, spacing)
        selected = mask & (distance <= radius if mode == "ring" else distance > radius)
        output[box][selected] = label
    return output


def outer_regions(labels, outer_radius, *, inner_radius=0, spacing=None,
                  ownership="conservative", exclude_mask=None, exclude_cavities=False):
    """Generate external regions at distances in (inner_radius, outer_radius].

    All original instance pixels are excluded. An additional Boolean mask can
    exclude other structures or restrict the available background. With
    exclude_cavities=True, retain only background connected to an acquisition
    face through the complement of the complete foreground, allowing diagonal
    connections in every spatial dimension.
    """
    labels = labels_array(labels)
    spacing = distances(spacing, labels.shape)
    outer_radius = radius_value(outer_radius, "outer_radius")
    inner_radius = radius_value(inner_radius, "inner_radius")
    if inner_radius > outer_radius:
        raise ValueError("inner_radius must not exceed outer_radius.")
    if ownership not in ("conservative", "nearest"):
        raise ValueError("ownership must be 'conservative' or 'nearest'.")
    if exclude_mask is not None:
        if (not isinstance(exclude_mask, np.ndarray) or np.ma.isMaskedArray(exclude_mask)
                or exclude_mask.dtype.kind != "b"):
            raise TypeError("exclude_mask must be an unmasked Boolean NumPy array.")
        if exclude_mask.shape != labels.shape:
            raise ValueError("exclude_mask must match the label raster shape.")
        exclude_mask = np.asarray(exclude_mask)
    if not isinstance(exclude_cavities, (bool, np.bool_)):
        raise TypeError("exclude_cavities must be Boolean.")
    output = np.zeros_like(labels)
    state = None
    if inner_radius == outer_radius or not labels.size:
        return output
    if exclude_cavities:
        structure = ndi.generate_binary_structure(labels.ndim, labels.ndim)
        blocked = ndi.binary_fill_holes(labels != 0, structure=structure)
        if exclude_mask is not None:
            blocked |= exclude_mask
        exclude_mask = blocked

    for label, box in instance_boxes(labels):
        box = padded_box(box, labels.shape, spacing, outer_radius)
        original = labels[box]
        distance = outside_distance(original == label, spacing)
        selected = (original == 0) & (distance > inner_radius) & (distance <= outer_radius)
        if exclude_mask is not None:
            selected &= ~exclude_mask[box]
        if selected.any():
            if state is None:
                state = ownership_buffer(labels.shape, ownership)
            add_claims(output[box], state[box], selected, label, distance)
    return output


def boundary_bands(labels, inside_radius, outside_radius, *, spacing=None,
                   ownership="conservative", exclude_mask=None, exclude_cavities=False):
    """Return one label raster containing interior and exterior boundary bands."""
    inner = inner_regions(labels, inside_radius, spacing=spacing)
    outer = outer_regions(labels, outside_radius, spacing=spacing, ownership=ownership,
                          exclude_mask=exclude_mask, exclude_cavities=exclude_cavities)
    np.copyto(outer, inner, where=inner != 0)
    return outer
