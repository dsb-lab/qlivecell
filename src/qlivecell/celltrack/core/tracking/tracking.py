"""Tracking configuration and compatibility imports for the tracking methods."""

import json
from numbers import Real

from ..tools.tiff_calibration import _physical_value
from ..tools.tools import _check_option_aliases, printfancy
from .greedy import greedy_tracking, track_greedy
from .hungarian import (_HUNGARIAN_COST_NAMES, _hungarian_cost_weights,
                        hungarian_tracking, track_hungarian)
from .lap import assignment_arguments, lap_arguments
from .trackastra import trackastra_arguments


_TRACKING_CENTER_KEYS = ("center_method", "center_scope", "plane_selection")
_LEGACY_TRACKING_CENTER = ("weighted", "representative_plane", "maximum_fluorescence")


_GREEDY_ALIASES = {
    "max_lateral_displacement": "distance_th",
    "max_axial_displacement": "z_th",
    "lateral_distance_units": "distance_th_units",
    "axial_distance_units": "z_th_units",
}
_HUNGARIAN_ALIASES = {
    "axial_penalty_threshold": "z_th",
    "lateral_distance_units": "distance_units",
    "axial_distance_units": "z_th_units",
}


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
    aliases = _GREEDY_ALIASES if greedy else _HUNGARIAN_ALIASES
    track_args = _check_option_aliases(track_args, aliases)
    units_key = "lateral_distance_units" if "lateral_distance_units" in track_args else aliases["lateral_distance_units"]
    units = track_args[units_key]
    if not isinstance(units, str) or units not in ("um", "px"):
        raise ValueError(f'{units_key} must be "um" or "px", got {units!r}.')

    lateral_limit = None
    if greedy:
        lateral_key = "max_lateral_displacement" if "max_lateral_displacement" in track_args else "distance_th"
        threshold = track_args[lateral_key]
        if not isinstance(threshold, Real):
            raise ValueError(f"{lateral_key} must be finite and positive.")
        lateral_limit = _physical_value(threshold, 1., lateral_key)
    else:
        weights = _hungarian_cost_weights(track_args)
        if weights.get("distance", 0.) == 0:
            return (1., 1.), None, 0., 1.

    lateral_scale_yx = (1., 1.)
    if units == "um":
        if y_size is None or x_size is None:
            raise ValueError(
                'Tracking in "um" requires X and Y pixel sizes. '
                f'Supply calibration["voxel_size_um"] or set {units_key}="px".'
            )
        lateral_scale_yx = (y_size, x_size)

    if slices == 1:
        return lateral_scale_yx, lateral_limit, 0., 1.

    axial_units_key = "axial_distance_units" if "axial_distance_units" in track_args else "z_th_units"
    axial_units = track_args[axial_units_key]
    if not isinstance(axial_units, str) or axial_units not in ("um", "planes"):
        raise ValueError(f'{axial_units_key} must be "um" or "planes", got {axial_units!r}.')
    canonical_axial_key = "max_axial_displacement" if greedy else "axial_penalty_threshold"
    axial_key = canonical_axial_key if canonical_axial_key in track_args else "z_th"
    threshold = track_args[axial_key]
    if not isinstance(threshold, Real):
        raise ValueError(f"{axial_key} must be finite and nonnegative.")
    axial_threshold = _physical_value(threshold, 1., axial_key, allow_zero=True)

    axial_scale = 1.
    if axial_units == "um":
        if z_size is None:
            raise ValueError(
                'An axial threshold in "um" requires Z spacing. '
                f'Supply calibration["voxel_size_um"] or set {axial_units_key}="planes".'
            )
        axial_scale = z_size
    elif not axial_threshold.is_integer():
        raise ValueError(f'{axial_key} must be a whole number when {axial_units_key}="planes".')
    return lateral_scale_yx, lateral_limit, axial_threshold, axial_scale


"""
checks necessary arguments.
"""
def check_tracking_args(tracking_arguments, available_tracking=("greedy", "hungarian", "lap", "trackastra")):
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


def _check_json_tracking_args(settings):
    for option, value in settings.items():
        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"{option} must be representable as JSON.") from error
    return settings


def fill_tracking_args(tracking_arguments):
    """Resolve native tracking settings before they can be used or saved."""
    tracking_method = tracking_arguments["method"]
    if tracking_method == "trackastra":
        return trackastra_arguments(tracking_arguments)
    if tracking_method in ("lap", "assignment"):
        result = lap_arguments(tracking_arguments)
        if not any(key in result for key in _TRACKING_CENTER_KEYS):
            result.update(center_scope="volume", center_method="geometric")
        _tracking_center_options(result)
        return _check_json_tracking_args(result)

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
    aliases = _GREEDY_ALIASES if tracking_method == "greedy" else _HUNGARIAN_ALIASES
    tracking_arguments = _check_option_aliases(tracking_arguments, aliases)
    for canonical, historical in aliases.items():
        if canonical in tracking_arguments:
            new_tracking_arguments[canonical] = new_tracking_arguments.pop(historical)
    if tracking_method == "hungarian" and "cost_weights" in tracking_arguments:
        new_tracking_arguments["cost_weights"] = None
        if not any(key in tracking_arguments for key in ("cost_attributes", "cost_ratios")):
            del new_tracking_arguments["cost_attributes"], new_tracking_arguments["cost_ratios"]
    for key in tracking_arguments:
        if key not in new_tracking_arguments and key not in _TRACKING_CENTER_KEYS:
            raise ValueError(f"Unknown {tracking_method} tracking argument {key!r}.")

    new_tracking_arguments.update(tracking_arguments)
    # The canonical thresholds are evaluated at Python float precision during calibration.
    for key in ("max_lateral_displacement", "max_axial_displacement", "axial_penalty_threshold"):
        value = new_tracking_arguments.get(key)
        if isinstance(value, Real) and not isinstance(value, (bool, int, float)):
            new_tracking_arguments[key] = float(value)
    _tracking_center_options(new_tracking_arguments)
    if tracking_method == "hungarian":
        weights = _hungarian_cost_weights(new_tracking_arguments)
        if "cost_weights" in new_tracking_arguments and "cost_attributes" in new_tracking_arguments:
            del new_tracking_arguments["cost_weights"]
        elif "cost_weights" in new_tracking_arguments:
            new_tracking_arguments["cost_weights"] = {
                name: weights[legacy] for name, legacy in _HUNGARIAN_COST_NAMES.items() if legacy in weights
            }
        if weights.get("distance", 0.) == 0 and any(key in tracking_arguments for key in _TRACKING_CENTER_KEYS):
            raise ValueError("Tracking center options require an active Hungarian distance cost.")
        if "cost_ratios" in new_tracking_arguments:
            for key in ("cost_attributes", "cost_ratios"):
                new_tracking_arguments[key] = list(new_tracking_arguments[key])

    return _check_json_tracking_args(new_tracking_arguments)

