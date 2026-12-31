"""Explicit identity edits and contact measurements."""
from math import prod

import numpy as np
from scipy import ndimage as ndi

from ._labels import distances, instance_boxes, instance_ids, label_sites, labels_array, validate_connectivity


def compact_labels(labels):
    """Renumber positive IDs in ascending order and return (raster, mapping)."""
    labels = labels_array(labels)
    output = np.zeros(labels.shape, dtype=labels.dtype)
    flat = output.ravel()
    mapping = {}
    for new_id, (old_id, sites) in enumerate(label_sites(labels), start=1):
        mapping[old_id] = new_id
        flat[sites] = new_id
    return output, mapping


def merge_instances(labels, ids, *, target_id):
    """Merge explicitly named, present IDs into a target among them."""
    labels = labels_array(labels)
    ids = instance_ids(ids)
    target_id = instance_ids((target_id,)).pop()
    if target_id not in ids:
        raise ValueError("target_id must be one of the selected IDs.")
    if max(ids) > np.iinfo(labels.dtype).max:
        raise ValueError("All selected IDs must be present in labels.")
    select = np.isin(labels, np.asarray(tuple(ids), dtype=labels.dtype), kind="sort")
    if len(np.unique(labels[select])) != len(ids):
        raise ValueError("All selected IDs must be present in labels.")
    output = labels.copy()
    output[select] = target_id
    return output, {label: target_id for label in sorted(ids)}


def split_disconnected_instances(labels, *, connectivity=1):
    """Keep the original ID on the largest component and number the others."""
    labels = labels_array(labels)
    connectivity = validate_connectivity(connectivity, labels.ndim)
    structure = ndi.generate_binary_structure(labels.ndim, connectivity)
    output = labels.copy()
    next_id = int(labels.max(initial=0)) + 1
    mapping = {}
    for label, box in instance_boxes(labels):
        components, count = ndi.label(labels[box] == label, structure)
        mapping[label] = (label,)
        if count == 1:
            continue
        if next_id + count - 2 > np.iinfo(np.uint64).max:
            raise OverflowError("No unused IDs above the input maximum fit uint64.")
        if next_id + count - 2 > np.iinfo(output.dtype).max:
            output = output.astype(np.uint64)
        sizes = np.bincount(components.ravel())
        largest = sizes[1:].argmax() + 1
        new_ids = np.arange(next_id, next_id + count - 1, dtype=np.uint64)
        values = np.insert(new_ids, largest - 1, np.uint64(label))
        selected = components != 0
        output[box][selected] = values[components[selected] - 1]
        mapping[label] = (label, *map(int, new_ids))
        next_id += count - 1
    return output, mapping


def instance_contacts(labels, *, spacing=None, return_regions=False):
    """Measure shared grid faces between distinct nonzero labels.

    Return a dictionary keyed by sorted pairs of original IDs. With
    return_regions=True also return a raster of the original labels on
    both sides of each measured interface.
    """
    labels = labels_array(labels)
    spacing = distances(spacing, labels.shape)
    if not isinstance(return_regions, (bool, np.bool_)):
        raise TypeError("return_regions must be Boolean.")
    regions = np.zeros_like(labels) if return_regions else None
    contacts = {}
    for axis in range(labels.ndim):
        first = [slice(None)] * labels.ndim
        second = first.copy()
        first[axis] = slice(None, -1)
        second[axis] = slice(1, None)
        first, second = tuple(first), tuple(second)
        a, b = labels[first], labels[second]
        shared = (a != b) & (a != 0) & (b != 0)
        if not shared.any():
            continue
        pairs = np.stack((a[shared], b[shared]), axis=1)
        pairs.sort(axis=1)
        pairs, counts = np.unique(pairs, axis=0, return_counts=True)
        face_measure = prod(step for i, step in enumerate(spacing) if i != axis)
        for (one, two), count in zip(pairs, counts):
            pair = int(one), int(two)
            contacts[pair] = contacts.get(pair, 0) + int(count) * face_measure
        if return_regions:
            regions[first][shared] = a[shared]
            regions[second][shared] = b[shared]
    return (contacts, regions) if return_regions else contacts
