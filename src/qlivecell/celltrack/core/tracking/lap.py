"""Native one-to-one temporal assignment with independent eligibility and costs.

The linear assignment framework is described by Jaqaman et al. (2008),
doi:10.1038/nmeth.1237. qlivecell uses SciPy's linear_sum_assignment with
its own displacement gates, native mask costs and per-endpoint nonmatches.
"""
from numbers import Integral, Real

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from ..dataclasses import _check_cell_label
from ..segmentation.overlap import compute_instance_overlaps
from ..tools.tools import _check_option_aliases


_LAP_UNIT_ALIASES = {"lateral_distance_units": "distance_units", "axial_distance_units": "z_th_units"}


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


def lap_arguments(arguments):
    """Resolve assignment settings with defaults only for active cost terms."""
    arguments = _check_option_aliases(arguments, _LAP_UNIT_ALIASES)
    lateral_units_key = 'lateral_distance_units' if 'lateral_distance_units' in arguments else 'distance_units'
    axial_units_key = 'axial_distance_units' if 'axial_distance_units' in arguments else 'z_th_units'
    filled = {
        'method': 'lap', lateral_units_key: 'um', axial_units_key: 'um',
        'max_displacement': None, 'cost_weights': {'distance': 1.},
    }
    for key in ('max_lateral_displacement', 'max_axial_displacement', 'unmatched_cost'):
        if key not in arguments:
            raise ValueError(f'{key} is required for assignment tracking.')
        filled[key] = arguments[key]
    for key, value in arguments.items():
        if key not in filled and key not in ('center_method', 'center_scope', 'plane_selection',
                                                 'distance_metric', 'distance_cost', 'overlap_metric', 'solver', 'motion_model',
                                                 'max_missing_observations', 'max_gap_seconds', 'gap_cost_penalty',
                                                 'gap_distance_metric', 'gap_distance_cost'):
            raise ValueError(f'Unknown assignment tracking argument {key!r}.')
        filled[key] = value
    filled['method'] = 'lap'
    for key in ('max_lateral_displacement', 'max_axial_displacement', 'unmatched_cost', 'max_displacement'):
        if key == 'max_displacement' and filled[key] is None:
            continue
        filled[key] = _limit(filled[key], key, zero=(key == 'max_axial_displacement'))
    if filled[lateral_units_key] not in ('px', 'um') or filled[axial_units_key] not in ('planes', 'um'):
        raise ValueError(f'LAP {lateral_units_key} must be px or um and {axial_units_key} must be planes or um.')
    if filled.get('solver', 'dense') not in ('dense', 'connected_components'):
        raise ValueError(f"LAP solver {filled['solver']!r} must be 'dense' or 'connected_components'.")
    weights = filled['cost_weights']
    if not isinstance(weights, dict) or not weights or not all(k in ('distance', 'overlap', 'size') for k in weights):
        raise ValueError('cost_weights must map unique distance, overlap or size names to weights.')
    weights = {name: _limit(weight, f'{name} weight', zero=True) for name, weight in weights.items()}
    if not any(weights.values()):
        raise ValueError('At least one association cost weight must be positive.')
    filled['cost_weights'] = weights
    if weights.get('distance', 0.) > 0:
        metric = filled.setdefault('distance_metric', 'lateral')
        if metric not in ('lateral', 'euclidean', 'anisotropic'):
            raise ValueError('distance_metric must be lateral, euclidean or anisotropic.')
        if filled.setdefault('distance_cost', 'linear') not in ('linear', 'squared'):
            raise ValueError('distance_cost must be linear or squared.')
    else:
        for option in ('distance_metric', 'distance_cost'):
            if option in arguments:
                raise ValueError(f'{option} requires a positive distance weight.')

    if weights.get('overlap', 0.) > 0:
        if filled.setdefault('overlap_metric', 'iou') not in ('iou', 'relative'):
            raise ValueError('overlap_metric must be iou or relative.')
    elif 'overlap_metric' in arguments:
        raise ValueError('overlap_metric requires a positive overlap weight.')
    _uses_constant_velocity(filled)
    missing_limit = filled.get('max_missing_observations', 0)
    if (not isinstance(missing_limit, Integral)
            or isinstance(missing_limit, (bool, np.bool_, np.timedelta64)) or missing_limit < 0):
        raise ValueError('max_missing_observations must be a nonnegative integer.')
    if 'max_missing_observations' in filled:
        filled['max_missing_observations'] = int(missing_limit)
    if filled.get('max_gap_seconds') is not None:
        if not missing_limit:
            raise ValueError('max_gap_seconds requires gap closing to be enabled.')
        filled['max_gap_seconds'] = _limit(filled['max_gap_seconds'], 'max_gap_seconds')
    if missing_limit and 'gap_cost_penalty' not in filled:
        raise ValueError('Specify gap_cost_penalty when gap closing is enabled.')
    if 'gap_cost_penalty' in filled:
        filled['gap_cost_penalty'] = _limit(filled['gap_cost_penalty'], 'gap_cost_penalty', zero=True)
    gap_metric = filled.get('gap_distance_metric')
    gap_cost = filled.get('gap_distance_cost')
    if missing_limit and weights.get('distance', 0.) == 0:
        if not isinstance(gap_metric, str) or gap_metric not in ('lateral', 'euclidean', 'anisotropic'):
            raise ValueError('Specify gap_distance_metric (lateral, euclidean or anisotropic) with zero adjacent distance weight.')
        if not isinstance(gap_cost, str) or gap_cost not in ('linear', 'squared'):
            raise ValueError('Specify gap_distance_cost (linear or squared) with zero adjacent distance weight.')
    elif 'gap_distance_metric' in filled or 'gap_distance_cost' in filled:
        raise ValueError('Gap-specific distance settings require enabled gaps and zero adjacent distance weight.')
    return filled


def lap_distances(voxel_size_zyx, tracking_args, n_z_planes):
    z_size, y_size, x_size = voxel_size_zyx
    tracking_args = _check_option_aliases(tracking_args, _LAP_UNIT_ALIASES)
    lateral_units_key = 'lateral_distance_units' if 'lateral_distance_units' in tracking_args else 'distance_units'
    axial_units_key = 'axial_distance_units' if 'axial_distance_units' in tracking_args else 'z_th_units'
    use_physical_xy = tracking_args[lateral_units_key] == 'um'
    use_physical_z = tracking_args[axial_units_key] == 'um'
    if use_physical_xy and (y_size is None or x_size is None):
        raise ValueError('Physical assignment requires X and Y pixel sizes.')
    if n_z_planes > 1 and use_physical_z and z_size is None:
        raise ValueError('Physical axial assignment requires Z spacing.')
    if n_z_planes > 1 and use_physical_xy != use_physical_z:
        if tracking_args['max_displacement'] is not None:
            raise ValueError('Full displacement requires matching lateral and axial units in a stack.')
        distance_metric = tracking_args.get('distance_metric', tracking_args.get('gap_distance_metric'))
        if distance_metric == 'euclidean' and tracking_args['max_axial_displacement'] > 0:
            raise ValueError('Euclidean distance_metric requires matching lateral and axial units when Z contributes.')
    return ((y_size, x_size) if use_physical_xy else (1., 1.), tracking_args['max_lateral_displacement'],
            tracking_args['max_axial_displacement'], z_size if n_z_planes > 1 and use_physical_z else 1.)


def _lap_eligibility(lateral_distances, axial_displacements, lateral_limit, axial_limit, full_limit):
    eligible = (lateral_distances <= lateral_limit) & (axial_displacements <= axial_limit)
    if full_limit is not None:
        eligible &= np.hypot(lateral_distances, axial_displacements) <= full_limit
    return eligible


def _lap_centers(previous_centers_zxy, current_centers_zxy):
    previous_centers_zxy = np.asarray(previous_centers_zxy, dtype=float).reshape(-1, 3)
    current_centers_zxy = np.asarray(current_centers_zxy, dtype=float).reshape(-1, 3)
    if not (np.all(np.isfinite(previous_centers_zxy)) and np.all(np.isfinite(current_centers_zxy))):
        raise ValueError('Assignment tracking centers must be finite.')
    return previous_centers_zxy, current_centers_zxy


def lap_geometry(
    previous_centers_zxy, current_centers_zxy, lateral_scale_yx, lateral_limit,
    axial_limit, axial_scale, full_limit=None, *, return_axial=False,
):
    previous_centers_zxy, current_centers_zxy = _lap_centers(previous_centers_zxy, current_centers_zxy)
    # Tracking positions are ZXY, but calibration follows ZYX.
    lateral_distances = cdist(
        previous_centers_zxy[:, 1:] * lateral_scale_yx[::-1],
        current_centers_zxy[:, 1:] * lateral_scale_yx[::-1],
    )
    axial_displacements = np.abs(previous_centers_zxy[:, 0, None] - current_centers_zxy[None, :, 0]) * axial_scale
    eligible = _lap_eligibility(lateral_distances, axial_displacements, lateral_limit, axial_limit, full_limit)
    if return_axial:
        return lateral_distances, axial_displacements, eligible
    return lateral_distances, eligible


def _spatial_lap_edges(previous_centers_zxy, current_centers_zxy, lateral_scale_yx, lateral_limit, axial_limit, axial_scale, full_limit):
    """Enumerate an XY superset, then apply the native inclusive gates."""
    previous_centers_zxy, current_centers_zxy = _lap_centers(previous_centers_zxy, current_centers_zxy)
    if not len(previous_centers_zxy) or not len(current_centers_zxy):
        empty_ids = np.empty(0, dtype=np.intp)
        empty_distances = np.empty(0)
        return empty_ids, empty_ids, empty_distances, empty_distances

    left_xy = previous_centers_zxy[:, 1:] * lateral_scale_yx[::-1]
    right_xy = current_centers_zxy[:, 1:] * lateral_scale_yx[::-1]
    # Dense cdist squares coordinate differences. Stay with that reference
    # when its rounding near underflow or overflow could differ from the tree.
    limits = np.finfo(float)
    if (lateral_limit < 2 * np.sqrt(limits.tiny) or
        max(np.max(np.abs(left_xy)), np.max(np.abs(right_xy)), lateral_limit) > np.sqrt(limits.max) / 4):
        return None

    # A Chebyshev box contains the lateral circle without requiring the tree
    # and cdist to make the same rounded decision on a Euclidean boundary.
    search_radius = np.nextafter(lateral_limit, np.inf)
    candidates = cKDTree(left_xy).sparse_distance_matrix(
        cKDTree(right_xy), search_radius, p=np.inf, output_type='coo_matrix')
    previous_indices, current_indices = candidates.row, candidates.col
    delta = left_xy[previous_indices] - right_xy[current_indices]
    with np.errstate(under='ignore'):
        lateral_distances = np.sqrt(delta[:, 0] * delta[:, 0] + delta[:, 1] * delta[:, 1])
    axial_displacements = np.abs(previous_centers_zxy[previous_indices, 0] - current_centers_zxy[current_indices, 0]) * axial_scale
    keep = _lap_eligibility(lateral_distances, axial_displacements, lateral_limit, axial_limit, full_limit)
    return previous_indices[keep], current_indices[keep], lateral_distances[keep], axial_displacements[keep]


def lap_pairs(costs, eligible, unmatched_cost):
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
    row_count, column_count = costs.shape
    # Subtract the cost of leaving both endpoints unmatched. Half scaling avoids overflow.
    scores = costs / 2 - unmatched_cost
    matrix = np.zeros((row_count, column_count + row_count))
    matrix[:, :column_count] = np.where(eligible & (scores < 0), scores, np.inf)
    row_indices, column_indices = linear_sum_assignment(matrix)
    if transpose:
        return sorted((int(j), int(i)) for i, j in zip(row_indices, column_indices) if j < column_count)
    return [(int(i), int(j)) for i, j in zip(row_indices, column_indices) if j < column_count]


def _improving_associations(costs, unmatched_cost):
    if not np.all(np.isfinite(costs)) or np.any(costs < 0):
        raise ValueError('Eligible association costs must be finite and nonnegative.')
    return costs / 2 - unmatched_cost < 0


def _lap_components(previous_count, current_count, previous_indices, current_indices):
    """Group edge indices by connected components of the eligible bipartite graph."""
    graph = csr_matrix(
        (np.ones(len(previous_indices), dtype=bool), (previous_indices, previous_count + current_indices)),
        shape=(previous_count + current_count, previous_count + current_count),
    )
    _, component = connected_components(graph, directed=False, return_labels=True)
    edge_component = component[previous_indices]
    order = np.argsort(edge_component, kind='stable')
    boundaries = np.flatnonzero(np.diff(edge_component[order])) + 1
    return np.split(order, boundaries)


def _solve_lap_components(components, previous_indices, current_indices, costs, unmatched_cost):
    pairs = []
    for group in components:
        if len(group) == 1:
            edge = group[0]
            pairs.append((int(previous_indices[edge]), int(current_indices[edge])))
            continue
        left, local_row = np.unique(previous_indices[group], return_inverse=True)
        right, local_col = np.unique(current_indices[group], return_inverse=True)
        matrix = np.zeros((len(left), len(right)))
        eligible = np.zeros(matrix.shape, dtype=bool)
        matrix[local_row, local_col] = costs[group]
        eligible[local_row, local_col] = True
        pairs.extend((int(left[i]), int(right[j])) for i, j in lap_pairs(matrix, eligible, unmatched_cost))
    return sorted(pairs)


def _component_lap_pairs(previous_count, current_count, previous_indices, current_indices, costs, unmatched_cost):
    keep = _improving_associations(costs, unmatched_cost)
    if not np.any(keep):
        return []
    previous_indices, current_indices, costs = previous_indices[keep], current_indices[keep], costs[keep]
    components = _lap_components(previous_count, current_count, previous_indices, current_indices)
    return _solve_lap_components(components, previous_indices, current_indices, costs, unmatched_cost)


def assign_tracked_labels(previous_tracked_labels, current_local_labels, pairs, max_label, *, resumed=None):
    continued = {j: previous_tracked_labels[i] for i, j in pairs}
    if resumed:
        continued.update(resumed)
    tracked_labels = []
    for j in range(len(current_local_labels)):
        if j in continued:
            identity = continued[j]
        else:
            max_label += 1
            _check_cell_label(max_label)
            identity = max_label
        tracked_labels.append(identity)
    return tracked_labels, max_label


def _lap_distance_cost(lateral_distances, axial_displacements, tracking_args, n_z_planes):
    """Normalize a calibrated displacement independently of the spatial gates."""
    lateral_limit = tracking_args['max_lateral_displacement']
    metric = tracking_args.get('distance_metric', 'lateral')
    if metric == 'euclidean':
        distance = np.hypot(lateral_distances, axial_displacements) / lateral_limit
    elif metric == 'anisotropic' and n_z_planes != 1 and tracking_args['max_axial_displacement'] > 0:
        axial_limit = tracking_args['max_axial_displacement']
        distance = np.hypot(lateral_distances / lateral_limit, axial_displacements / axial_limit) / np.sqrt(2.)
    else:
        distance = lateral_distances / lateral_limit
    if tracking_args.get('distance_cost', 'linear') == 'squared':
        distance = distance ** 2
    return distance


def _lap_pair_costs(
    lateral_distances, axial_displacements, tracking_args, previous_raster, current_raster,
    previous_local_labels, current_local_labels, previous_indices, current_indices, n_z_planes,
):
    """Evaluate native costs only for eligible pairs, with one feature scan per raster pair."""
    weights = {name: weight for name, weight in tracking_args.get('cost_weights', {'distance': 1.}).items() if weight}
    scale = max(weights.values())
    total = sum(weight / scale for weight in weights.values())
    costs = np.zeros(lateral_distances.shape)
    if 'distance' in weights:
        distance = _lap_distance_cost(lateral_distances, axial_displacements, tracking_args, n_z_planes)
        costs[:] = distance * ((weights['distance'] / scale) / total)
    if not costs.size or ('overlap' not in weights and 'size' not in weights):
        return costs

    if 'overlap' in weights:
        before_sizes, after_sizes, overlaps = compute_instance_overlaps(previous_raster, current_raster)
    else:
        before_sizes = np.bincount(previous_raster.ravel())
        after_sizes = np.bincount(current_raster.ravel())
    for k, (i, j) in enumerate(zip(previous_indices, current_indices)):
        # COMB-01 stored positive IDs are one above logical local tracking IDs.
        previous_stored_value, current_stored_value = previous_local_labels[i] + 1, current_local_labels[j] + 1
        if 'overlap' in weights:
            record = overlaps.get((previous_stored_value, current_stored_value))
            agreement = 0.
            if record is not None:
                if tracking_args.get('overlap_metric', 'iou') == 'iou':
                    agreement = record['iou']
                else:
                    agreement = max(record['fraction_A'], record['fraction_B'])
            costs[k] += (1 - agreement) * ((weights['overlap'] / scale) / total)
        if 'size' in weights:
            u, v = before_sizes[previous_stored_value], after_sizes[current_stored_value]
            costs[k] += (1 - min(u, v) / max(u, v)) * ((weights['size'] / scale) / total)
    return costs


def lap_association_cost(
    lateral_distances, eligible, tracking_args, previous_raster, current_raster,
    previous_local_labels, current_local_labels, *, axial_displacements=None, n_z_planes=None,
):
    weights = tracking_args.get('cost_weights', {})
    previous_indices, current_indices = np.nonzero(eligible) if weights.get('overlap') or weights.get('size') else ((), ())
    eligible_axial = None if axial_displacements is None else axial_displacements[eligible]
    costs = np.zeros(lateral_distances.shape)
    costs[eligible] = _lap_pair_costs(lateral_distances[eligible], eligible_axial, tracking_args, previous_raster, current_raster,
                                        previous_local_labels, current_local_labels, previous_indices, current_indices, n_z_planes)
    return costs



def _lap_observation_pairs(
    previous_centers_zxy, current_centers_zxy, tracking_args, distance_calibration,
    previous_raster, current_raster, previous_local_labels, current_local_labels, n_z_planes,
):
    lateral_scale_yx, lateral_limit, axial_limit, axial_scale = distance_calibration
    geometry = (lateral_scale_yx, lateral_limit, axial_limit, axial_scale, tracking_args['max_displacement'])
    if tracking_args.get('solver', 'dense') == 'connected_components':
        edges = _spatial_lap_edges(previous_centers_zxy, current_centers_zxy, *geometry)
        if edges is not None:
            previous_indices, current_indices, lateral_distances, axial_displacements = edges
            costs = _lap_pair_costs(lateral_distances, axial_displacements, tracking_args, previous_raster, current_raster,
                                       previous_local_labels, current_local_labels, previous_indices, current_indices, n_z_planes)
            return _component_lap_pairs(len(previous_local_labels), len(current_local_labels), previous_indices, current_indices,
                                               costs, tracking_args['unmatched_cost'])

    lateral_distances, axial_displacements, eligible = lap_geometry(previous_centers_zxy, current_centers_zxy, *geometry, return_axial=True)
    costs = lap_association_cost(lateral_distances, eligible, tracking_args, previous_raster, current_raster, previous_local_labels,
                                    current_local_labels, axial_displacements=axial_displacements, n_z_planes=n_z_planes)
    return lap_pairs(costs, eligible, tracking_args['unmatched_cost'])


def _uses_constant_velocity(tracking_args):
    motion_model = tracking_args.get('motion_model', 'last')
    if not isinstance(motion_model, str) or motion_model not in ('last', 'constant_velocity'):
        raise ValueError('motion_model must be last or constant_velocity.')
    return motion_model == 'constant_velocity'


def _validated_elapsed_time(elapsed_time_s, previous_time_s, subject):
    message = f'{subject} requires finite, strictly increasing elapsed acquisition times in seconds.'
    if not isinstance(elapsed_time_s, Real) or isinstance(elapsed_time_s, (bool, np.bool_, np.timedelta64)):
        raise ValueError(message)
    try:
        elapsed_time_s = float(elapsed_time_s)
    except OverflowError as error:
        raise ValueError(message) from error
    if not np.isfinite(elapsed_time_s) or (
        previous_time_s is not None
        and (elapsed_time_s <= previous_time_s or not np.isfinite(elapsed_time_s - previous_time_s))
    ):
        raise ValueError(message)
    return elapsed_time_s


def predict_tracking_center(last_center_zxy, elapsed_time_s, last_time_s, earlier_observation):
    """Extrapolate two observed centers in native ZXY sample coordinates."""
    if earlier_observation is None:
        return last_center_zxy
    earlier_center_zxy, earlier_time_s = earlier_observation
    velocity = (np.asarray(last_center_zxy) - earlier_center_zxy) / (last_time_s - earlier_time_s)
    center_zxy = last_center_zxy + velocity * (elapsed_time_s - last_time_s)
    if not np.all(np.isfinite(center_zxy)):
        raise ValueError('Constant-velocity tracking produced a nonfinite prediction.')
    return center_zxy


def _reconnect_lap_gaps(lost, available, current_centers_zxy, tracking_args,
                        distance_calibration, elapsed_time_s, n_z_planes, gap_cost_penalty):
    """Match only reciprocal unique eligible gap candidates."""
    if not lost or not available:
        return {}
    tracked_labels = list(lost)
    previous_centers_zxy = []
    for tracked_label in tracked_labels:
        _, center_zxy, last_time_s, earlier = lost[tracked_label]
        if tracking_args.get('motion_model') == 'constant_velocity':
            center_zxy = predict_tracking_center(center_zxy, elapsed_time_s, last_time_s, earlier)
        previous_centers_zxy.append(center_zxy)
    lateral, axial, eligible = lap_geometry(
        previous_centers_zxy, [current_centers_zxy[index] for index in available],
        *distance_calibration, tracking_args['max_displacement'], return_axial=True,
    )
    gap_args = tracking_args
    if 'gap_distance_metric' in tracking_args:
        gap_args = dict(tracking_args, distance_metric=tracking_args['gap_distance_metric'],
                        distance_cost=tracking_args['gap_distance_cost'])
    costs = _lap_distance_cost(lateral, axial, gap_args, n_z_planes)
    costs += gap_cost_penalty
    eligible &= costs / 2 < tracking_args['unmatched_cost']
    eligible &= (eligible.sum(axis=1) == 1)[:, None] & (eligible.sum(axis=0) == 1)[None, :]
    return {available[current_index]: tracked_labels[previous_index]
            for previous_index, current_index in zip(*np.where(eligible))}


def track_lap(observations, tracking_args, distance_calibration, *, n_z_planes=None):
    """Stream saved observations and return local-to-tracked logical label changes."""
    previous_tracked_labels = previous_centers_zxy = previous_raster = previous_local_labels = None
    max_label = 0
    label_correspondence = []
    use_motion = _uses_constant_velocity(tracking_args)
    previous_time_s = None
    earlier_observations = {}
    lost = {}
    missing_limit = tracking_args.get('max_missing_observations', 0)
    max_gap_seconds = tracking_args.get('max_gap_seconds')
    if missing_limit:
        if 'gap_cost_penalty' not in tracking_args:
            raise ValueError('Specify gap_cost_penalty when gap closing is enabled.')
        gap_cost_penalty = _limit(tracking_args['gap_cost_penalty'], 'gap_cost_penalty', zero=True)
    for observation_index, observation in enumerate(observations):
        current_local_labels, current_centers_zxy, current_raster, elapsed_time_s = observation
        if use_motion or max_gap_seconds is not None:
            subject = 'Constant-velocity tracking' if use_motion else 'Time-limited gap reconnection'
            elapsed_time_s = _validated_elapsed_time(elapsed_time_s, previous_time_s, subject)
        if previous_tracked_labels is None:
            tracked_labels = current_local_labels
            max_label = max(current_local_labels, default=0)
        else:
            association_centers_zxy = previous_centers_zxy
            if use_motion:
                association_centers_zxy = [
                    predict_tracking_center(center_zxy, elapsed_time_s, previous_time_s,
                                            earlier_observations.get(tracked_label))
                    for tracked_label, center_zxy in zip(previous_tracked_labels, previous_centers_zxy)
                ]
            pairs = _lap_observation_pairs(
                association_centers_zxy, current_centers_zxy, tracking_args, distance_calibration,
                previous_raster, current_raster, previous_local_labels, current_local_labels, n_z_planes,
            )
            resumed = {}
            if missing_limit:
                lost = {
                    tracked_label: entry for tracked_label, entry in lost.items()
                    if observation_index - entry[0] - 1 <= missing_limit
                    and (max_gap_seconds is None or elapsed_time_s - entry[2] <= max_gap_seconds)
                }
                assigned_current = {index for _, index in pairs}
                available = [index for index in range(len(current_local_labels)) if index not in assigned_current]
                resumed = _reconnect_lap_gaps(
                    lost, available, current_centers_zxy, tracking_args,
                    distance_calibration, elapsed_time_s, n_z_planes, gap_cost_penalty,
                )
            tracked_labels, max_label = assign_tracked_labels(
                previous_tracked_labels, current_local_labels, pairs, max_label, resumed=resumed,
            )
            next_earlier = {}
            if use_motion:
                next_earlier = {
                    previous_tracked_labels[index]: (previous_centers_zxy[index], previous_time_s)
                    for index, _ in pairs
                }
                for tracked_label in resumed.values():
                    next_earlier[tracked_label] = lost[tracked_label][1:3]
            if missing_limit:
                for tracked_label in resumed.values():
                    del lost[tracked_label]
                linked_previous = {index for index, _ in pairs}
                for index, tracked_label in enumerate(previous_tracked_labels):
                    if index not in linked_previous:
                        lost[tracked_label] = (
                            observation_index - 1, previous_centers_zxy[index], previous_time_s,
                            earlier_observations.get(tracked_label),
                        )
            earlier_observations = next_earlier
        label_correspondence.append([[source, target] for source, target in zip(current_local_labels, tracked_labels) if source != target])
        previous_tracked_labels, previous_centers_zxy = tracked_labels, current_centers_zxy
        previous_raster, previous_local_labels = current_raster, current_local_labels
        previous_time_s = elapsed_time_s
    return label_correspondence


# Historical entry points retain positional and keyword calling conventions.
assignment_arguments = lap_arguments


def assignment_distances(voxel_size, args, slices):
    return lap_distances(voxel_size, args, slices)


def _assignment_eligibility(lateral, axial, lateral_limit, axial_limit, full_limit):
    return _lap_eligibility(lateral, axial, lateral_limit, axial_limit, full_limit)


def _assignment_centers(previous, current):
    return _lap_centers(previous, current)


def assignment_geometry(previous, current, scale, lateral_limit, axial_limit, z_scale, full_limit=None, *, return_axial=False):
    return lap_geometry(previous, current, scale, lateral_limit, axial_limit, z_scale, full_limit, return_axial=return_axial)


def _spatial_assignment_edges(previous, current, scale, lateral_limit, axial_limit, z_scale, full_limit):
    return _spatial_lap_edges(previous, current, scale, lateral_limit, axial_limit, z_scale, full_limit)


assignment_pairs = lap_pairs


def _assignment_components(n, m, row, col):
    return _lap_components(n, m, row, col)


def _solve_assignment_components(components, row, col, costs, unmatched_cost):
    return _solve_lap_components(components, row, col, costs, unmatched_cost)


def _component_assignment_pairs(n, m, row, col, costs, unmatched_cost):
    return _component_lap_pairs(n, m, row, col, costs, unmatched_cost)


def assign_identities(previous_ids, current_ids, pairs, max_label):
    return assign_tracked_labels(previous_ids, current_ids, pairs, max_label)


def _assignment_distance_cost(lateral, axial, args, slices):
    return _lap_distance_cost(lateral, axial, args, slices)


def native_association_cost(lateral, eligible, args, previous_raster, current_raster, previous_local, current_local, *, axial=None, slices=None):
    return lap_association_cost(lateral, eligible, args, previous_raster, current_raster, previous_local, current_local, axial_displacements=axial, n_z_planes=slices)


def _observation_assignment_pairs(previous_centers, centers, args, distances, previous_raster, raster, previous_local, current_local, slices):
    return _lap_observation_pairs(previous_centers, centers, args, distances, previous_raster, raster, previous_local, current_local, slices)


def assignment_correspondence(observations, args, distances, *, slices=None):
    return track_lap(observations, args, distances, n_z_planes=slices)

def _native_pair_costs(lateral, axial, args, previous_raster, current_raster, previous_local, current_local,
                       row, col, slices):
    return _lap_pair_costs(
        lateral, axial, args, previous_raster, current_raster, previous_local, current_local, row, col, slices
    )
