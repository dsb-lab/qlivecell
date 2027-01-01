"""Historical mutual-nearest-neighbor tracking."""

from math import hypot

import numpy as np

from ..dataclasses import MAX_CELL_LABEL, _check_cell_label


def track_greedy(
    labels_by_observation, centers_by_observation, lateral_scale_yx,
    max_lateral_displacement, max_axial_displacement, max_label=0, *, axial_scale=1.,
):
    """Match adjacent observations using native ZXY centers and independent Y/X scales."""
    max_label = max(max_label, 0)
    _check_cell_label(max_label)
    max_label = int(max_label)
    y_size, x_size = lateral_scale_yx
    tracked_labels = []
    tracked_centers = []
    label_correspondence = []
    # Compare adjacent observations in order.
    for observation_index, local_labels in enumerate(labels_by_observation):
        for local_label in local_labels:
            _check_cell_label(local_label)
        label_correspondence.append([])
        # Keep the original labels in the first observation.
        if observation_index == 0:
            tracked_labels.append(labels_by_observation[0])
            tracked_centers.append(centers_by_observation[0])
            for local_label in local_labels:
                max_label = max(max_label, int(local_label))
                label_correspondence[0].append([local_label, local_label])
            continue

        tracked_labels.append([])
        tracked_centers.append([])
        matched_current_indices = set()
        if len(tracked_labels[observation_index - 1]) and len(local_labels):
            # Axially excluded pairs cannot win against an eligible finite distance.
            lateral_distances = np.full((len(tracked_labels[observation_index - 1]), len(local_labels)), np.inf)

            for previous_index in range(len(tracked_labels[observation_index - 1])):
                z1, x1, y1 = tracked_centers[observation_index - 1][previous_index]
                for current_index in range(len(labels_by_observation[observation_index])):
                    z2, x2, y2 = centers_by_observation[observation_index][current_index]
                    if abs(z1 - z2) * axial_scale > max_axial_displacement:
                        continue
                    dx = (x1 - x2) * x_size
                    dy = (y1 - y2) * y_size
                    lateral_distances[previous_index, current_index] = hypot(dx, dy)

            # Find the nearest earlier detection for every current detection.
            nearest_previous_indices = np.argmin(lateral_distances, axis=0)

            # Find the nearest current detection for every earlier detection.
            nearest_current_indices = np.argmin(lateral_distances, axis=1)

            for previous_index, current_index in enumerate(nearest_current_indices):
                # Accept only mutual nearest neighbors within the strict lateral threshold.
                if previous_index == nearest_previous_indices[current_index]:
                    if lateral_distances[previous_index, current_index] < max_lateral_displacement:
                        matched_current_indices.add(current_index)
                        label_correspondence[observation_index].append(
                            [labels_by_observation[observation_index][current_index], tracked_labels[observation_index - 1][previous_index]]
                        )
                        tracked_labels[observation_index].append(tracked_labels[observation_index - 1][previous_index])
                        tracked_centers[observation_index].append(centers_by_observation[observation_index][current_index])

        for current_index in range(len(local_labels)):
            # Allocate an identity to each remaining current detection.
            if current_index not in matched_current_indices:
                if max_label == MAX_CELL_LABEL:
                    raise OverflowError("Maximum cell label capacity exceeded.")
                max_label += 1
                label_correspondence[observation_index].append([labels_by_observation[observation_index][current_index], max_label])
                tracked_labels[observation_index].append(max_label)
                tracked_centers[observation_index].append(centers_by_observation[observation_index][current_index])
    return tracked_labels, label_correspondence


def greedy_tracking(TLabels, TCenters, lateral_scale, dist_th, z_th, lab_max=0, *, z_scale=1.):
    """Call Greedy with the historical keyword names."""
    return track_greedy(TLabels, TCenters, lateral_scale, dist_th, z_th, lab_max, axial_scale=z_scale)
