"""Historical Hungarian tracking and its method-specific costs."""

from collections.abc import Iterable, Mapping, Set, Sized
from math import hypot
from numbers import Real

import numpy as np
from munkres import Munkres
from scipy.spatial.distance import directed_hausdorff

from ..dataclasses import MAX_CELL_LABEL, _check_cell_label


def _hungarian_cost_weights(track_args):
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


def hungarian_tracking(
    TLabels,
    TCenters,
    TOutlines,
    TMasks,
    lateral_scale,
    z_th,
    track_args,
    lab_max=0,
    *,
    z_scale=1.,
):
    lab_max = max(lab_max, 0)
    _check_cell_label(lab_max)
    labmax = int(lab_max)
    y_size, x_size = lateral_scale

    cost_dict = _hungarian_cost_weights(track_args)
    distance_weight = cost_dict.get("distance", 0.)
    volume_weight = cost_dict.get("volume")
    shape_weight = cost_dict.get("shape")
    use_volume = volume_weight is not None and volume_weight != 0
    use_shape = shape_weight is not None and shape_weight != 0

    FinalLabels = []
    label_correspondance = []

    FinalLabels.append(TLabels[0])
    lc = []
    for lab in TLabels[0]:
        _check_cell_label(lab)
        labmax = max(labmax, int(lab))
        lc.append([lab, lab])
    label_correspondance.append(lc)
    for t in range(1, len(TLabels)):
        FinalLabels_t = []
        label_correspondance_t = []

        labs1 = TLabels[t - 1]
        labs2 = TLabels[t]
        for lab in labs2:
            _check_cell_label(lab)

        if distance_weight != 0:
            pos1, pos2 = TCenters[t - 1], TCenters[t]
        if use_volume:
            masks1, masks2 = TMasks[t - 1], TMasks[t]
        if use_shape:
            outs1, outs2 = TOutlines[t - 1], TOutlines[t]

        cost_matrix = []
        for i in range(len(labs1)):
            row = []
            for j in range(len(labs2)):
                cost = 0
                if distance_weight != 0:
                    if abs(pos1[i][0] - pos2[j][0]) * z_scale > z_th:
                        distance = 100.0
                    else:
                        dx = (pos1[i][1] - pos2[j][1]) * x_size
                        dy = (pos1[i][2] - pos2[j][2]) * y_size
                        distance = hypot(dx, dy)
                    cost += distance * distance_weight

                # Keep the original addition order and numeric types for explicit zero weights.
                if volume_weight is not None:
                    volume_diff = abs(len(masks1[i]) - len(masks2[j])) if use_volume else 0
                    cost += volume_diff * volume_weight
                if shape_weight is not None:
                    shape_diff = directed_hausdorff(outs1[i], outs2[j])[0] if use_shape else 0.
                    cost += shape_diff * shape_weight
                row.append(cost)

            cost_matrix.append(row)

        # Create an instance of the Munkres class
        m = Munkres()

        # Solve the assignment problem using the Hungarian algorithm
        try:
            indexes = m.compute(cost_matrix)
        except IndexError:
            indexes = []

        # Print the matched cell pairs
        for row, column in indexes:
            label1 = labs1[row]
            # get the updated corresponding label
            label1idx = np.where(np.array(label_correspondance[t - 1])[:, 0] == label1)[
                0
            ][0]

            label1 = np.array(label_correspondance[t - 1])[:, 1][label1idx]

            label2 = labs2[column]
            label_correspondance_t.append([label2, label1])
            FinalLabels_t.append(label1)

        for lab in labs2:
            if lab not in np.array(label_correspondance_t).reshape(-1, 2)[:, 0]:
                if labmax == MAX_CELL_LABEL:
                    raise OverflowError("Maximum cell label capacity exceeded.")
                labmax += 1
                label_correspondance_t.append([lab, labmax])
                FinalLabels_t.append(labmax)
        FinalLabels.append(FinalLabels_t)
        label_correspondance.append(label_correspondance_t)

    return FinalLabels, label_correspondance
