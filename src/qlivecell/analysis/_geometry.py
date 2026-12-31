"""Common calibrated geometry and assignment for cropped instance masks."""
from math import ceil

import numpy as np
from scipy import ndimage as ndi

from ._labels import number


def radius_value(value, name):
    value = number(value, name)
    if value < 0:
        raise ValueError(f"{name} must be nonnegative.")
    return value


def padded_box(box, shape, spacing, radius):
    expanded = []
    for axis, length, step in zip(box, shape, spacing):
        extra = ceil(min(length, radius / step))
        expanded.append(slice(max(0, axis.start - extra), min(length, axis.stop + extra)))
    return tuple(expanded)


def outside_distance(mask, spacing):
    return ndi.distance_transform_edt(~mask, sampling=spacing)


def inside_distance(mask, spacing):
    # The first unacquired sample is treated as background.
    padded = np.pad(mask, 1)
    return ndi.distance_transform_edt(padded, sampling=spacing)[(slice(1, -1),) * mask.ndim]


def ownership_buffer(shape, ownership):
    if ownership == "conservative":
        return np.zeros(shape, dtype=bool)
    if ownership == "nearest":
        return np.full(shape, np.inf)
    raise ValueError("ownership must be 'conservative' or 'nearest'.")


def add_claims(output, state, eligible, label, distances=None):
    """Update output and tie evidence using originally unowned candidates."""
    if state.dtype.kind == "b":
        collision = eligible & (output != 0)
        output[eligible & ~state & ~collision] = label
        state[collision] = True
        output[collision] = 0
    else:
        ties = eligible & (distances == state)
        better = eligible & (distances < state)
        output[ties] = 0
        output[better] = label
        state[better] = distances[better]
