from collections.abc import Iterable, Mapping, Set, Sized
from math import hypot
from numbers import Real

import numpy as np
from munkres import Munkres
from scipy.spatial.distance import directed_hausdorff

from ..dataclasses import MAX_CELL_LABEL, _check_cell_label
from ..tools.tiff_calibration import _physical_value
from ..tools.tools import printfancy
from .assignment import assignment_arguments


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


_TRACKING_CENTER_KEYS = ("center_method", "center_scope", "plane_selection")
_LEGACY_TRACKING_CENTER = ("weighted", "representative_plane", "maximum_fluorescence")


def _tracking_center_options(track_args):
    if not any(key in track_args for key in _TRACKING_CENTER_KEYS):
        return _LEGACY_TRACKING_CENTER

    center_method = track_args.get("center_method", "weighted")
    center_scope = track_args.get("center_scope", "representative_plane")
    if not isinstance(center_method, str) or center_method not in ("weighted", "geometric"):
        raise ValueError('center_method must be "weighted" or "geometric".')
    if not isinstance(center_scope, str) or center_scope not in ("representative_plane", "volume"):
        raise ValueError('center_scope must be "representative_plane" or "volume".')
    if center_scope == "volume":
        if "plane_selection" in track_args:
            raise ValueError('plane_selection requires center_scope="representative_plane".')
        return center_method, center_scope, None
    plane_selection = track_args.get("plane_selection", "maximum_area")
    if not isinstance(plane_selection, str) or plane_selection not in (
        "maximum_fluorescence", "maximum_area", "geometric_center",
    ):
        raise ValueError('plane_selection must be "maximum_fluorescence", "maximum_area" or "geometric_center".')
    return center_method, center_scope, plane_selection


def tracking_distances(voxel_size, track_args, slices):
    z_size, y_size, x_size = voxel_size
    greedy = track_args["method"] == "greedy"
    units_key = "distance_th_units" if greedy else "distance_units"
    units = track_args[units_key]
    if not isinstance(units, str) or units not in ("um", "px"):
        raise ValueError(f'{units_key} must be "um" or "px", got {units!r}.')

    distance_th = None
    if greedy:
        threshold = track_args["distance_th"]
        if not isinstance(threshold, Real):
            raise ValueError("distance_th must be finite and positive.")
        distance_th = _physical_value(threshold, 1., "distance_th")
    else:
        weights = _hungarian_cost_weights(track_args)
        if weights.get("distance", 0.) == 0:
            return (1., 1.), None, 0., 1.

    lateral_scale = (1., 1.)
    if units == "um":
        if y_size is None or x_size is None:
            raise ValueError(
                'Tracking in "um" requires X and Y pixel sizes. '
                f'Supply calibration["voxel_size_um"] or set {units_key}="px".'
            )
        lateral_scale = (y_size, x_size)

    if slices == 1:
        return lateral_scale, distance_th, 0., 1.

    z_units = track_args["z_th_units"]
    if not isinstance(z_units, str) or z_units not in ("um", "planes"):
        raise ValueError(f'z_th_units must be "um" or "planes", got {z_units!r}.')
    threshold = track_args["z_th"]
    if not isinstance(threshold, Real):
        raise ValueError("z_th must be finite and nonnegative.")
    z_th = _physical_value(threshold, 1., "z_th", allow_zero=True)

    z_scale = 1.
    if z_units == "um":
        if z_size is None:
            raise ValueError(
                'An axial threshold in "um" requires Z spacing. '
                'Supply calibration["voxel_size_um"] or set z_th_units="planes".'
            )
        z_scale = z_size
    elif not z_th.is_integer():
        raise ValueError('z_th must be a whole number when z_th_units="planes".')
    return lateral_scale, distance_th, z_th, z_scale


def greedy_tracking(
    TLabels, TCenters, lateral_scale, dist_th, z_th, lab_max=0, *, z_scale=1.
):
    lab_max = max(lab_max, 0)
    _check_cell_label(lab_max)
    labmax = int(lab_max)
    y_size, x_size = lateral_scale
    FinalLabels = []
    FinalCenters = []
    label_correspondance = []
    # for each time track to the previous one
    for t, labs in enumerate(TLabels):
        for lab in labs:
            _check_cell_label(lab)
        label_correspondance.append([])
        # if the first time, labels remain the same
        if t == 0:
            FinalLabels.append(TLabels[0])
            FinalCenters.append(TCenters[0])
            for lab in labs:
                labmax = max(labmax, int(lab))
                label_correspondance[0].append([lab, lab])
            continue

        # if not first time, we need to fill the correspondance
        FinalLabels.append([])
        FinalCenters.append([])
        matched = set()
        if len(FinalLabels[t - 1]) and len(labs):
            # Axially excluded pairs cannot win against an eligible finite distance.
            Dists = np.full((len(FinalLabels[t - 1]), len(labs)), np.inf)

            # for each label at t-1
            for i in range(len(FinalLabels[t - 1])):
                z1, x1, y1 = FinalCenters[t - 1][i]
                for j in range(len(TLabels[t])):
                    z2, x2, y2 = TCenters[t][j]
                    if abs(z1 - z2) * z_scale > z_th:
                        continue
                    dx = (x1 - x2) * x_size
                    dy = (y1 - y2) * y_size
                    Dists[i, j] = hypot(dx, dy)

            # for each future cell, which is their closest past one
            a = np.argmin(Dists, axis=0)  # max prob for each future cell to be a past cell

            # for each past cell, which is their closest future one
            b = np.argmin(Dists, axis=1)  # max prob for each past cell to be a future one

            # for each past cell
            for i, j in enumerate(b):
                # j is the index of the closest future cell to cell i
                # check if the closes cell to j cell is i
                if i == a[j]:
                    # check if their distance is below a th
                    if Dists[i, j] < dist_th:
                        # save correspondance and final label
                        matched.add(j)
                        label_correspondance[t].append(
                            [TLabels[t][j], FinalLabels[t - 1][i]]
                        )
                        FinalLabels[t].append(FinalLabels[t - 1][i])
                        FinalCenters[t].append(TCenters[t][j])

        # for each future cell
        for j in range(len(labs)):
            # check if the future cell is in the correspondance
            if j not in matched:
                # if not, save it as a new label
                if labmax == MAX_CELL_LABEL:
                    raise OverflowError("Maximum cell label capacity exceeded.")
                labmax += 1
                label_correspondance[t].append([TLabels[t][j], labmax])
                FinalLabels[t].append(labmax)
                FinalCenters[t].append(TCenters[t][j])
    return FinalLabels, label_correspondance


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


"""
checks necessary arguments.
"""
def check_tracking_args(tracking_arguments, available_tracking=("greedy", "hungarian", "lap")):
    if "method" not in tracking_arguments.keys():
        printfancy("No tracking method provided. Using greedy algorithm (if needed)")
        printfancy()
        tracking_arguments["method"] = "greedy"

    if "time_step" in tracking_arguments:
        raise ValueError("Set acquisition timing in calibration using time_interval_s or elapsed_times_s.")

    method = tracking_arguments["method"]
    if method == "assignment":
        method = "lap"
    if method not in available_tracking:
        raise ValueError(f"Unknown tracking method {method!r}. Choose from {tuple(available_tracking)}.")
    return


"""
fills rest of arguments
"""


def fill_tracking_args(tracking_arguments):
    tracking_method = tracking_arguments["method"]
    if tracking_method in ("lap", "assignment"):
        result = assignment_arguments(tracking_arguments)
        if not any(key in result for key in _TRACKING_CENTER_KEYS):
            result.update(center_scope="volume", center_method="geometric")
        _tracking_center_options(result)
        return result

    if tracking_method == "hungarian":
        new_tracking_arguments = {
            "method": "hungarian",
            "distance_units": "um",
            "z_th": 2.0,
            "z_th_units": "um",
            "cost_attributes": ["distance", "volume", "shape"],
            "cost_ratios": [0.6, 0.2, 0.2],
        }

    elif tracking_method == "greedy":
        new_tracking_arguments = {
            "method": "greedy",
            "distance_th": 7.5,
            "distance_th_units": "um",
            "z_th": 2.0,
            "z_th_units": "um",
        }
    for key in tracking_arguments:
        if key not in new_tracking_arguments and key not in _TRACKING_CENTER_KEYS:
            raise ValueError(f"Unknown {tracking_method} tracking argument {key!r}.")

    new_tracking_arguments.update(tracking_arguments)
    _tracking_center_options(new_tracking_arguments)
    if tracking_method == "hungarian":
        weights = _hungarian_cost_weights(new_tracking_arguments)
        if weights.get("distance", 0.) == 0 and any(key in tracking_arguments for key in _TRACKING_CENTER_KEYS):
            raise ValueError("Tracking center options require an active Hungarian distance cost.")

    return new_tracking_arguments

