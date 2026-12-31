"""Native one-to-one temporal assignment with independent eligibility and costs."""
from numbers import Real

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from ..dataclasses import _check_cell_label


def _limit(value, key, *, zero=False):
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_, np.timedelta64)):
        raise ValueError(f'{key} must be a finite real number.')
    try:
        value = float(value)
    except OverflowError as error:
        raise ValueError(f'{key} exceeds float64 range.') from error
    if not np.isfinite(value) or value < 0 or (value == 0 and not zero):
        raise ValueError(f'{key} must be finite and {"nonnegative" if zero else "positive"}.')
    return value


def assignment_arguments(arguments):
    """Validate opt-in settings without inheriting historical Hungarian policies."""
    filled = dict(method='assignment', distance_units='um', z_th_units='um', max_displacement=None)
    for key in ('max_lateral_displacement', 'max_axial_displacement', 'unmatched_cost'):
        if key not in arguments:
            raise ValueError(f'{key} is required for assignment tracking.')
        filled[key] = arguments[key]
    for key, value in arguments.items():
        if key not in filled and key not in ('center_method', 'center_scope', 'plane_selection'):
            raise ValueError(f'Unknown assignment tracking argument {key!r}.')
        filled[key] = value
    for key in ('max_lateral_displacement', 'max_axial_displacement', 'unmatched_cost', 'max_displacement'):
        if key == 'max_displacement' and filled[key] is None:
            continue
        filled[key] = _limit(filled[key], key, zero=(key == 'max_axial_displacement'))
    if filled['distance_units'] not in ('px', 'um') or filled['z_th_units'] not in ('planes', 'um'):
        raise ValueError('Assignment distance_units must be px or um and z_th_units must be planes or um.')
    return filled


def assignment_distances(voxel_size, args, slices):
    z, y, x = voxel_size
    use_physical_xy = args['distance_units'] == 'um'
    use_physical_z = args['z_th_units'] == 'um'
    if use_physical_xy and (y is None or x is None):
        raise ValueError('Physical assignment requires X and Y pixel sizes.')
    if slices > 1 and use_physical_z and z is None:
        raise ValueError('Physical axial assignment requires Z spacing.')
    if slices > 1 and args['max_displacement'] is not None and use_physical_xy != use_physical_z:
        raise ValueError('Full displacement requires matching lateral and axial units in a stack.')
    return ((y, x) if use_physical_xy else (1., 1.), args['max_lateral_displacement'],
            args['max_axial_displacement'], z if slices > 1 and use_physical_z else 1.)


def assignment_geometry(previous, current, scale, lateral_limit, axial_limit, z_scale, full_limit=None):
    previous = np.asarray(previous, dtype=float).reshape(-1, 3)
    current = np.asarray(current, dtype=float).reshape(-1, 3)
    if not (np.all(np.isfinite(previous)) and np.all(np.isfinite(current))):
        raise ValueError('Assignment tracking centers must be finite.')
    # Tracking positions are ZXY, but calibration follows ZYX.
    lateral = cdist(previous[:, 1:] * scale[::-1], current[:, 1:] * scale[::-1])
    axial = np.abs(previous[:, 0, None] - current[None, :, 0]) * z_scale
    eligible = (lateral <= lateral_limit) & (axial <= axial_limit)
    if full_limit is not None:
        eligible &= np.hypot(lateral, axial) <= full_limit
    return lateral, eligible


def assignment_pairs(costs, eligible, unmatched_cost):
    """Return index pairs minimizing link costs plus unmatched_cost per endpoint."""
    costs = np.asarray(costs, dtype=float)
    eligible = np.asarray(eligible, dtype=bool)
    if costs.shape != eligible.shape or costs.ndim != 2:
        raise ValueError('Costs and eligibility must have the same two-dimensional shape.')
    if not np.all(np.isfinite(costs[eligible])) or np.any(costs[eligible] < 0):
        raise ValueError('Eligible association costs must be finite and nonnegative.')
    if not np.any(eligible):
        return []
    transpose = costs.shape[0] > costs.shape[1]
    if transpose:
        costs, eligible = costs.T, eligible.T
    n, m = costs.shape
    # Subtract the cost of leaving both endpoints unmatched. Half scaling avoids overflow.
    scores = costs / 2 - unmatched_cost
    matrix = np.zeros((n, m + n))
    matrix[:, :m] = np.where(eligible & (scores < 0), scores, np.inf)
    rows, cols = linear_sum_assignment(matrix)
    if transpose:
        return sorted((int(j), int(i)) for i, j in zip(rows, cols) if j < m)
    return [(int(i), int(j)) for i, j in zip(rows, cols) if j < m]


def assign_identities(previous_ids, current_ids, pairs, max_label):
    continued = {j: previous_ids[i] for i, j in pairs}
    identities = []
    for j in range(len(current_ids)):
        if j in continued:
            identity = continued[j]
        else:
            max_label += 1
            _check_cell_label(max_label)
            identity = max_label
        identities.append(identity)
    return identities, max_label


def assignment_correspondence(observations, args, distances):
    """Stream saved observations and return local-to-tracked logical label changes."""
    scale, lateral_limit, axial_limit, z_scale = distances
    previous_ids = previous_centers = None
    max_label = 0
    changes = []
    for current_ids, centers, raster, elapsed in observations:
        if previous_ids is None:
            identities = current_ids
            max_label = max(current_ids, default=0)
        else:
            lateral, eligible = assignment_geometry(previous_centers, centers, scale, lateral_limit, axial_limit,
                                                     z_scale, args['max_displacement'])
            pairs = assignment_pairs(lateral / lateral_limit, eligible, args['unmatched_cost'])
            identities, max_label = assign_identities(previous_ids, current_ids, pairs, max_label)
        changes.append([[source, target] for source, target in zip(current_ids, identities) if source != target])
        previous_ids, previous_centers = identities, centers
    return changes
