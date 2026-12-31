"""Validate and run ordered postprocessing on native label rasters."""
from collections.abc import Mapping
from numbers import Integral

import numpy as np

from ....analysis import filter_instances, measure_instances, morph_instances, select_instance_ids
from ....analysis._geometry import radius_value
from ....analysis._labels import distances, labels_array, number, validate_connectivity


_MEASUREMENT_AXES = {
    "count": "",
    "area": "yx",
    "volume": "zyx",
    "equivalent_diameter": None,
    "maximum_diameter": None,
    "central_plane": "",
    "central_plane_area": "yx",
    "maximum_cross_sectional_area": "yx",
    "occupied_z_planes": "",
    "z_extent": "z",
    "extent": "",
    "aspect_ratio": None,
    "solidity": "",
    "component_count": "",
    "largest_component_fraction": "",
    "border_distance": None,
    "border_contact": "",
}
_PLANE_MEASUREMENTS = {"area", "solidity"}
_STACK_MEASUREMENTS = {
    "volume", "central_plane", "central_plane_area", "maximum_cross_sectional_area",
    "occupied_z_planes", "z_extent",
}
_RADIAL = {"erosion", "dilation", "opening", "closing"}
_ADDITIVE = {"dilation", "closing", "fill_holes"}
_CONNECTED = {"fill_holes", "remove_fragments", "largest_component"}


def _check_keys(config, allowed, method):
    unknown = config.keys() - allowed
    if unknown:
        raise ValueError(f"{method} has unknown or inapplicable arguments {sorted(unknown, key=str)}.")


def _operation_spacing(shape, axes, voxel_size, required, units, units_key, description):
    if not isinstance(units, str) or units not in ("um", "px"):
        raise ValueError(f"{description} {units_key} must be 'um' or 'px'.")
    if units == "px" or not required:
        return None

    missing = [axis for axis, value in zip(axes, voxel_size) if axis in required and value is None]
    if missing:
        raise ValueError(
            f"{description} requires physical calibration for {', '.join(missing).upper()}. "
            "Supply the missing voxel_size_um values manually "
            f"(experiment calibration['voxel_size_um'] in ZYX order), or set {units_key}='px'."
        )

    # The analysis API accepts complete spacing. Neutral values are only
    # supplied on axes unused by every requested measurement in this step.
    spacing = []
    for axis, value in zip(axes, voxel_size):
        spacing.append(number(value, f"{description} voxel_size_um ({axis.upper()})")
                       if axis in required else 1.0)
    try:
        return distances(spacing, shape)
    except ValueError as error:
        raise ValueError(f"{description} calibration is invalid. {error}") from error


def _check_filter(config, shape, axes, voxel_size):
    method = "filter_instances"
    _check_keys(config, {"method", "criteria", "units", "border_axes", "connectivity"}, method)
    criteria = config.get("criteria")
    if not isinstance(criteria, Mapping) or not criteria:
        raise ValueError("filter_instances requires a nonempty criteria mapping.")

    allowed = _MEASUREMENT_AXES.keys() - (_STACK_MEASUREMENTS if len(shape) == 2 else _PLANE_MEASUREMENTS)
    border_measurements = {"border_distance", "border_contact"}
    component_measurements = {"component_count", "largest_component_fraction"}
    border_axes = config.get("border_axes")
    if border_axes is None:
        border_axes = axes
    if "border_axes" in config and not criteria.keys() & border_measurements:
        raise ValueError("filter_instances border_axes requires a border measurement.")
    if (not isinstance(border_axes, str) or not border_axes
            or set(border_axes) - set(axes) or len(set(border_axes)) != len(border_axes)):
        raise ValueError(f"filter_instances border_axes must select distinct axes from {axes!r}.")
    if "connectivity" in config and not criteria.keys() & component_measurements:
        raise ValueError("filter_instances connectivity requires a component measurement.")
    connectivity = validate_connectivity(config.get("connectivity", 1), len(shape))

    normalized = {}
    required = set()
    calibrated = []
    for name, bounds in criteria.items():
        if name not in allowed:
            raise ValueError(f"filter_instances measurement {name!r} is unsupported for {axes.upper()} labels.")
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise ValueError(f"filter_instances criterion {name!r} requires a (minimum, maximum) pair.")
        normalized[name] = tuple(bounds)

        measurement_axes = _MEASUREMENT_AXES[name]
        if name == "border_distance":
            measurement_axes = border_axes
        elif name == "maximum_diameter":
            measurement_axes = "".join(axis for axis, length in zip(axes, shape) if length != 1)
        elif measurement_axes is None:
            measurement_axes = axes
        if measurement_axes:
            calibrated.append(name)
            required.update(measurement_axes)

    # Reuse the standalone bound checks without reading the label raster.
    try:
        select_instance_ids({}, normalized)
    except (TypeError, ValueError) as error:
        raise type(error)(f"filter_instances {error}") from error
    description = f"filter_instances ({', '.join(calibrated)})" if calibrated else method
    spacing = _operation_spacing(shape, axes, voxel_size, required,
                                 config.get("units", "um"), "units", description)
    return dict(method=method, criteria=normalized, spacing=spacing,
                border_axes=border_axes, connectivity=connectivity)


def _check_morphology(config, method, shape, axes, voxel_size):
    allowed = {"method", "scope", "on_empty"}
    if method in _ADDITIVE:
        allowed.add("ownership")
    if method in _CONNECTED:
        allowed.add("connectivity")
    if method in _RADIAL:
        amount_key, units_key = "radius", "radius_units"
    elif method == "fill_holes":
        amount_key, units_key = "max_hole_size", "units"
    elif method == "remove_fragments":
        amount_key, units_key = "min_size", "units"
    else:
        amount_key, units_key = None, None
    if amount_key is not None:
        allowed.update((amount_key, units_key))
    _check_keys(config, allowed, method)

    scope = config.get("scope", "plane" if len(shape) == 2 else None)
    if len(shape) == 2:
        if not isinstance(scope, str) or scope != "plane":
            raise ValueError(f"{method} requires scope='plane' for YX labels. Volume scope requires ZYX labels.")
    elif not isinstance(scope, str) or scope not in ("plane", "volume"):
        raise ValueError(f"{method} requires scope='plane' or scope='volume' for ZYX labels.")

    operation = dict(method=method, scope=scope)
    if amount_key is not None:
        if amount_key not in config:
            raise ValueError(f"{method} requires {amount_key}.")
        amount = radius_value(config[amount_key], f"{method} {amount_key}")
        native = slice(-2, None) if scope == "plane" else slice(None)
        operation[amount_key] = amount
        operation["spacing"] = _operation_spacing(
            shape[native], axes[native], voxel_size[native], axes[native],
            config.get(units_key, "um"), units_key, f"{method} ({scope} scope)",
        )
    connectivity = config.get("connectivity")
    if connectivity is not None:
        operation["connectivity"] = validate_connectivity(connectivity, 2 if scope == "plane" else 3)
    if "ownership" in config:
        ownership = config["ownership"]
        if not isinstance(ownership, str) or ownership not in ("conservative", "nearest"):
            raise ValueError(f"{method} ownership must be 'conservative' or 'nearest'.")
        operation["ownership"] = ownership
    if "on_empty" in config:
        on_empty = config["on_empty"]
        if not isinstance(on_empty, str) or on_empty not in ("remove", "keep", "raise"):
            raise ValueError(f"{method} on_empty must be 'remove', 'keep' or 'raise'.")
        operation["on_empty"] = on_empty
    return operation


def check_postprocessing_args(postprocessing_args=None, *, spatial_shape, voxel_size_um=None):
    """Return independent, ordered settings for postprocess_labels.

    spatial_shape is native YX or ZYX. voxel_size_um contains positive
    micrometre steps or None for unknown axes, in native order. For YX,
    an experiment's ZYX tuple can also be supplied. Only axes needed by
    physical steps require known spacing. None and [] disable the workflow.
    """
    if postprocessing_args is None:
        return []
    if not isinstance(postprocessing_args, list):
        raise TypeError("postprocessing_args must be a list of operation dictionaries or None.")
    if not postprocessing_args:
        return []

    try:
        shape = tuple(spatial_shape)
    except TypeError as error:
        raise TypeError("spatial_shape must contain YX or ZYX dimensions.") from error
    if (len(shape) not in (2, 3) or any(
        not isinstance(size, Integral) or isinstance(size, (bool, np.bool_, np.timedelta64))
        or size < 0 for size in shape
    )):
        raise ValueError("spatial_shape must contain nonnegative integer YX or ZYX dimensions.")
    axes = "yx" if len(shape) == 2 else "zyx"
    if isinstance(voxel_size_um, (str, bytes, Mapping)):
        raise TypeError("voxel_size_um must be a sequence of spacings or None.")
    try:
        voxel_size = tuple(voxel_size_um) if voxel_size_um is not None else (None,) * len(shape)
    except TypeError as error:
        raise TypeError("voxel_size_um must be a sequence of spacings or None.") from error
    if len(shape) == 2 and len(voxel_size) == 3:
        voxel_size = voxel_size[-2:]
    if len(voxel_size) != len(shape):
        raise ValueError(f"voxel_size_um must match the {axes.upper()} axes or use experiment ZYX order.")

    operations = []
    for index, config in enumerate(postprocessing_args):
        if not isinstance(config, dict):
            raise TypeError(f"postprocessing_args operation {index} must be a dictionary.")
        method = config.get("method")
        if not isinstance(method, str):
            raise ValueError(f"postprocessing_args operation {index} requires a method name.")
        if method == "filter_instances":
            operations.append(_check_filter(config, shape, axes, voxel_size))
        elif method in _RADIAL or method in _CONNECTED:
            operations.append(_check_morphology(config, method, shape, axes, voxel_size))
        else:
            raise ValueError(f"Unsupported postprocessing method {method!r}.")
    return operations


def postprocess_labels(labels, operations=None):
    """Apply validated settings to labels of the shape used during validation.

    A disabled workflow returns the same raster. Active steps never modify
    their input. Plane-scoped morphology applies on_empty independently
    to each ID in each section, retaining original IDs across sections.
    """
    if not operations:
        return labels
    result = labels_array(labels)
    for operation in operations:
        args = operation.copy()
        method = args.pop("method")
        if method == "filter_instances":
            criteria = args.pop("criteria")
            measurements = measure_instances(result, properties=criteria, **args)
            retained = select_instance_ids(measurements, criteria)
            result = filter_instances(result, retained)
        else:
            scope = args.pop("scope")
            if scope == "plane" and result.ndim == 3:
                edited = np.empty_like(result)
                for z, plane in enumerate(result):
                    edited[z] = morph_instances(plane, method, **args)
                result = edited
            else:
                result = morph_instances(result, method, **args)
    return result
