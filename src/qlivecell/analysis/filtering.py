"""Whole-instance selection and filtering."""
from numbers import Integral, Real

import numpy as np

from ._labels import instance_ids, labels_array, number


def _bound(value, name):
    if value is None:
        return None
    if isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)):
        return int(value)
    return number(value, name)


def select_instance_ids(measurements, criteria):
    """Select IDs passing every inclusive (minimum, maximum) criterion.

    Use None for an unbounded side. Boolean measurements, such as border
    contact, can be compared with the integer bounds 0 and 1.
    """
    bounds = {}
    for name, (minimum, maximum) in criteria.items():
        minimum = _bound(minimum, f"{name} minimum")
        maximum = _bound(maximum, f"{name} maximum")
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(f"{name} minimum must not exceed its maximum.")
        bounds[name] = minimum, maximum
    ids = instance_ids(measurements)
    selected = []
    for label in sorted(ids):
        row = measurements[label]
        keep = True
        for name, (minimum, maximum) in bounds.items():
            value = row[name]
            if isinstance(value, np.generic):
                value = value.item()
            if not isinstance(value, Real):
                raise TypeError(f"{name} must be a scalar numerical measurement.")
            if not isinstance(value, Integral) and not np.isfinite(value):
                keep = False
            if (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
                keep = False
        if keep:
            selected.append(label)
    return tuple(selected)


def filter_instances(labels, instance_ids_to_filter, *, keep=True):
    """Copy the raster while keeping or rejecting the requested IDs."""
    labels = labels_array(labels)
    if not isinstance(keep, (bool, np.bool_)):
        raise TypeError("keep must be Boolean.")
    ids = instance_ids(instance_ids_to_filter)
    representable = [label for label in ids if label <= np.iinfo(labels.dtype).max]
    selected = np.isin(labels, np.asarray(representable, dtype=labels.dtype), kind="sort")
    output = labels.copy()
    output[~selected if keep else selected] = 0
    return output
