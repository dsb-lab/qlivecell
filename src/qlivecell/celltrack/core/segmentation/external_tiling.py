"""Prepare and collect external YX and ZYX segmentation tiles."""

from numbers import Integral, Real

import numpy as np

from .spatial_resampling import SPATIAL_METHODS
from .tiling import _iter_fixed_tiles


def _check_tiling_args(tiling_args, method):
    """Validate the explicit working-grid options before inference."""
    if tiling_args is None:
        return None
    if not isinstance(tiling_args, dict):
        raise TypeError("tiling_args must be a dictionary or None.")
    if method in ("custom2D", "stardist2D", "cellpose2D"):
        axes, dimensions = "YX", "two"
    elif method in ("custom3D", "cellpose3D"):
        axes, dimensions = "ZYX", "three"
    else:
        raise ValueError("External tiling supports custom2D, stardist2D, cellpose2D, custom3D and cellpose3D.")
    keys = {"core_shape", "halo", "overlap_threshold", "min_intersection", "ambiguity_margin"}
    if tiling_args.keys() != keys:
        missing = sorted(keys - tiling_args.keys())
        extra = sorted(tiling_args.keys() - keys, key=str)
        raise ValueError(f"Invalid tiling_args keys. Missing: {missing}. Unexpected: {extra}.")

    checked = {}
    for name, minimum in (("core_shape", 1), ("halo", 0)):
        values = tiling_args[name]
        if (not isinstance(values, (tuple, list, np.ndarray))
                or (isinstance(values, np.ndarray) and values.ndim != 1)
                or len(values) != len(axes) or any(
                    not isinstance(value, Integral) or isinstance(value, (bool, np.bool_, np.timedelta64))
                    or value < minimum for value in values
                )):
            qualifier = "positive" if minimum else "nonnegative"
            raise ValueError(f"{name} must contain {dimensions} {qualifier} {axes} integer lengths.")
        checked[name] = tuple(int(value) for value in values)
    for name in ("overlap_threshold", "ambiguity_margin"):
        value = tiling_args[name]
        if not isinstance(value, Real) or isinstance(value, (bool, np.bool_, np.timedelta64)) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be a finite real number in [0, 1].")
        checked[name] = float(value)
    support = tiling_args["min_intersection"]
    if not isinstance(support, Integral) or isinstance(support, (bool, np.bool_, np.timedelta64)) or support < 1:
        raise ValueError("min_intersection must be a positive integer.")
    checked["min_intersection"] = int(support)
    return checked


def _active_tiling_args(tiling_args, native_shape, preprocessing_args):
    """A covering core uses the ordinary inference path on the achieved grid."""
    if tiling_args is None:
        return None
    shape = native_shape[-len(tiling_args["core_shape"]):]
    if preprocessing_args and preprocessing_args[-1]["method"] in SPATIAL_METHODS:
        working = preprocessing_args[-1]["shape"]
        shape = (*shape[:-len(working)], *working)
    if all(core >= length for core, length in zip(tiling_args["core_shape"], shape)):
        return None
    return tiling_args


def _predict_tile(image, predict, read):
    """Give the adapter a private read and detach its returned labels."""
    selection = (read[0], slice(None), *read[1:]) if len(read) == 3 else (Ellipsis, *read)
    labels = predict(image[selection].copy())
    # A custom predictor can return a view or reuse an output buffer.
    return labels.copy() if isinstance(labels, np.ndarray) else labels


def _tile_records(image, predict, core_shape, halo, *, cellpose3d=False):
    """Plan fixed-grid reads and predict labels only as the stitcher requests them."""
    shape = (image.shape[0], *image.shape[-2:]) if len(core_shape) == 3 else image.shape[-2:]
    regions = list(_iter_fixed_tiles(shape, core_shape, halo))
    if cellpose3d and any(axis.stop - axis.start < 2 for read, _, _ in regions for axis in read):
        raise ValueError("External cellpose3D tiling requires at least two samples per spatial axis in every read.")
    return regions, (_predict_tile(image, predict, read) for read, _, _ in regions)
