"""Tracking configuration and compatibility imports for the tracking methods."""

from numbers import Real

from ..tools.tiff_calibration import _physical_value
from ..tools.tools import printfancy
from .greedy import greedy_tracking
from .hungarian import _hungarian_cost_weights, hungarian_tracking
from .lap import assignment_arguments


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

