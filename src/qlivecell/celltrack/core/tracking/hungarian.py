"""Historical Hungarian tracking and its method-specific costs."""

from collections.abc import Iterable, Mapping, Set, Sized
from math import hypot
from numbers import Real

import numpy as np
from munkres import Munkres
from scipy.spatial.distance import directed_hausdorff

from ..dataclasses import MAX_CELL_LABEL, _check_cell_label
from ..tools.tools import _check_option_aliases


_HUNGARIAN_COST_NAMES = {
    "distance": "distance",
    "representative_plane_area": "volume",
    "outline_distance": "shape",
}


def _hungarian_cost_weights(track_args):
    if "cost_weights" not in track_args:
        return _legacy_cost_weights(track_args)
    cost_weights = track_args["cost_weights"]
    if not isinstance(cost_weights, dict):
        raise ValueError("Hungarian cost_weights must be a dictionary.")
    names = {name: historical for name, historical in _HUNGARIAN_COST_NAMES.items() if name != historical}
    checked_weights = _check_option_aliases(cost_weights, names)
    weights = {}
    for name, value in checked_weights.items():
        historical = _HUNGARIAN_COST_NAMES.get(name, name)
        if historical not in _HUNGARIAN_COST_NAMES.values():
            raise ValueError(f"Unknown Hungarian cost attribute {name!r}.")
        if (not isinstance(value, Real) or isinstance(value, (bool, np.bool_, np.timedelta64))
                or not -np.inf < value < np.inf):
            raise ValueError(f"cost_weights for {name!r} must contain finite real numbers.")
        if isinstance(value, (int, np.integer)):
            serializable = int(value)
        else:
            serializable = float(value)
        if serializable != value:
            raise ValueError(f"cost_weights for {name!r} cannot be represented exactly as a JSON number.")
        weights[historical] = serializable
    if "cost_attributes" in track_args or "cost_ratios" in track_args:
        # Legacy defaults may supply one of the vectors in a mixed configuration.
        historical_weights = _legacy_cost_weights(track_args)
        if historical_weights != weights:
            raise ValueError("Conflicting Hungarian cost_weights and cost_attributes/cost_ratios.")
        return historical_weights
    return weights


def _legacy_cost_weights(track_args):
    attributes = track_args["cost_attributes"]
    ratios = track_args["cost_ratios"]
    for field, values in (("cost_attributes", attributes), ("cost_ratios", ratios)):
        if (not isinstance(values, Iterable) or not isinstance(values, Sized)
                or isinstance(values, (str, bytes, bytearray, Mapping, Set))):
            raise TypeError(f"{field} must be an ordered vector.")
        if isinstance(values, np.ndarray) and values.ndim != 1:
            raise ValueError(f"{field} must be one-dimensional.")
    if len(attributes) != len(ratios):
        raise ValueError("cost_attributes and cost_ratios must have the same length.")

    weights = {}
    for attribute, ratio in zip(attributes, ratios):
        if not isinstance(attribute, str) or attribute not in ("distance", "volume", "shape"):
            raise ValueError(f"Unknown Hungarian cost attribute {attribute!r}.")
        if (not isinstance(ratio, Real) or isinstance(ratio, (bool, np.bool_, np.timedelta64))
                or not -np.inf < ratio < np.inf):
            raise ValueError(f"cost_ratios for {attribute!r} must contain finite real numbers.")
        # Preserve the last supplied weight for repeated cost names.
        weights[attribute] = ratio
    return weights


def track_hungarian(
    labels_by_observation,
    centers_by_observation,
    outlines_by_observation,
    masks_by_observation,
    lateral_scale_yx,
    axial_penalty_threshold,
    tracking_args,
    max_label=0,
    *,
    axial_scale=1.,
):
    """Assign adjacent detections using ZXY centers and representative-plane XY features."""
    max_label = max(max_label, 0)
    _check_cell_label(max_label)
    max_label = int(max_label)
    y_size, x_size = lateral_scale_yx

    weights = _hungarian_cost_weights(tracking_args)
    distance_weight = weights.get("distance", 0.)
    plane_area_weight = weights.get("volume")
    outline_weight = weights.get("shape")
    use_plane_area = plane_area_weight is not None and plane_area_weight != 0
    use_outline = outline_weight is not None and outline_weight != 0

    tracked_labels = []
    label_correspondence = []

    tracked_labels.append(labels_by_observation[0])
    first_label_correspondence = []
    for local_label in labels_by_observation[0]:
        _check_cell_label(local_label)
        max_label = max(max_label, int(local_label))
        first_label_correspondence.append([local_label, local_label])
    label_correspondence.append(first_label_correspondence)
    for observation_index in range(1, len(labels_by_observation)):
        current_tracked_labels = []
        current_label_correspondence = []

        previous_local_labels = labels_by_observation[observation_index - 1]
        current_local_labels = labels_by_observation[observation_index]
        for local_label in current_local_labels:
            _check_cell_label(local_label)

        if distance_weight != 0:
            previous_centers_zxy, current_centers_zxy = centers_by_observation[observation_index - 1], centers_by_observation[observation_index]
        if use_plane_area:
            previous_masks_xy, current_masks_xy = masks_by_observation[observation_index - 1], masks_by_observation[observation_index]
        if use_outline:
            previous_outlines_xy, current_outlines_xy = outlines_by_observation[observation_index - 1], outlines_by_observation[observation_index]

        cost_matrix = []
        for previous_index in range(len(previous_local_labels)):
            cost_row = []
            for current_index in range(len(current_local_labels)):
                cost = 0
                if distance_weight != 0:
                    if abs(previous_centers_zxy[previous_index][0] - current_centers_zxy[current_index][0]) * axial_scale > axial_penalty_threshold:
                        distance = 100.0
                    else:
                        dx = (previous_centers_zxy[previous_index][1] - current_centers_zxy[current_index][1]) * x_size
                        dy = (previous_centers_zxy[previous_index][2] - current_centers_zxy[current_index][2]) * y_size
                        distance = hypot(dx, dy)
                    cost += distance * distance_weight

                # Keep the original addition order and numeric types for explicit zero weights.
                if plane_area_weight is not None:
                    plane_area_difference = abs(len(previous_masks_xy[previous_index]) - len(current_masks_xy[current_index])) if use_plane_area else 0
                    cost += plane_area_difference * plane_area_weight
                if outline_weight is not None:
                    outline_distance = directed_hausdorff(previous_outlines_xy[previous_index], current_outlines_xy[current_index])[0] if use_outline else 0.
                    cost += outline_distance * outline_weight
                cost_row.append(cost)

            cost_matrix.append(cost_row)

        solver = Munkres()

        # Solve the assignment problem using the Hungarian algorithm
        try:
            index_pairs = solver.compute(cost_matrix)
        except IndexError:
            index_pairs = []

        for previous_index, current_index in index_pairs:
            previous_local_label = previous_local_labels[previous_index]
            previous_correspondence_index = np.where(np.array(label_correspondence[observation_index - 1])[:, 0] == previous_local_label)[
                0
            ][0]

            previous_tracked_label = np.array(label_correspondence[observation_index - 1])[:, 1][previous_correspondence_index]

            current_local_label = current_local_labels[current_index]
            current_label_correspondence.append([current_local_label, previous_tracked_label])
            current_tracked_labels.append(previous_tracked_label)

        for local_label in current_local_labels:
            if local_label not in np.array(current_label_correspondence).reshape(-1, 2)[:, 0]:
                if max_label == MAX_CELL_LABEL:
                    raise OverflowError("Maximum cell label capacity exceeded.")
                max_label += 1
                current_label_correspondence.append([local_label, max_label])
                current_tracked_labels.append(max_label)
        tracked_labels.append(current_tracked_labels)
        label_correspondence.append(current_label_correspondence)

    return tracked_labels, label_correspondence


def hungarian_tracking(TLabels, TCenters, TOutlines, TMasks, lateral_scale, z_th, track_args,
                       lab_max=0, *, z_scale=1.):
    """Call historical Hungarian with the historical keyword names."""
    return track_hungarian(TLabels, TCenters, TOutlines, TMasks, lateral_scale, z_th, track_args,
                           lab_max, axial_scale=z_scale)
