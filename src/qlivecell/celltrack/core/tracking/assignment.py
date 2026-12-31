"""Native one-to-one temporal assignment with independent eligibility and costs.

The linear assignment framework is described by Jaqaman et al. (2008),
doi:10.1038/nmeth.1237. qlivecell uses SciPy's linear_sum_assignment with
its own displacement gates, native mask costs and per-endpoint nonmatches.
"""
from numbers import Real

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from ..dataclasses import _check_cell_label
from ..segmentation.overlap import compute_instance_overlaps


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
    """Resolve assignment settings with defaults only for active cost terms."""
    filled = dict(method='lap', distance_units='um', z_th_units='um', max_displacement=None,
                  cost_weights={'distance': 1.})
    for key in ('max_lateral_displacement', 'max_axial_displacement', 'unmatched_cost'):
        if key not in arguments:
            raise ValueError(f'{key} is required for assignment tracking.')
        filled[key] = arguments[key]
    for key, value in arguments.items():
        if key not in filled and key not in ('center_method', 'center_scope', 'plane_selection',
                                                 'distance_metric', 'distance_cost', 'overlap_metric', 'solver'):
            raise ValueError(f'Unknown assignment tracking argument {key!r}.')
        filled[key] = value
    filled['method'] = 'lap'
    for key in ('max_lateral_displacement', 'max_axial_displacement', 'unmatched_cost', 'max_displacement'):
        if key == 'max_displacement' and filled[key] is None:
            continue
        filled[key] = _limit(filled[key], key, zero=(key == 'max_axial_displacement'))
    if filled['distance_units'] not in ('px', 'um') or filled['z_th_units'] not in ('planes', 'um'):
        raise ValueError('Assignment distance_units must be px or um and z_th_units must be planes or um.')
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
    return filled


def assignment_distances(voxel_size, args, slices):
    z, y, x = voxel_size
    use_physical_xy = args['distance_units'] == 'um'
    use_physical_z = args['z_th_units'] == 'um'
    if use_physical_xy and (y is None or x is None):
        raise ValueError('Physical assignment requires X and Y pixel sizes.')
    if slices > 1 and use_physical_z and z is None:
        raise ValueError('Physical axial assignment requires Z spacing.')
    if slices > 1 and use_physical_xy != use_physical_z:
        if args['max_displacement'] is not None:
            raise ValueError('Full displacement requires matching lateral and axial units in a stack.')
        if args.get('distance_metric') == 'euclidean' and args['max_axial_displacement'] > 0:
            raise ValueError('Euclidean distance_metric requires matching lateral and axial units when Z contributes.')
    return ((y, x) if use_physical_xy else (1., 1.), args['max_lateral_displacement'],
            args['max_axial_displacement'], z if slices > 1 and use_physical_z else 1.)


def _assignment_eligibility(lateral, axial, lateral_limit, axial_limit, full_limit):
    eligible = (lateral <= lateral_limit) & (axial <= axial_limit)
    if full_limit is not None:
        eligible &= np.hypot(lateral, axial) <= full_limit
    return eligible


def _assignment_centers(previous, current):
    previous = np.asarray(previous, dtype=float).reshape(-1, 3)
    current = np.asarray(current, dtype=float).reshape(-1, 3)
    if not (np.all(np.isfinite(previous)) and np.all(np.isfinite(current))):
        raise ValueError('Assignment tracking centers must be finite.')
    return previous, current


def assignment_geometry(previous, current, scale, lateral_limit, axial_limit, z_scale, full_limit=None,
                        *, return_axial=False):
    previous, current = _assignment_centers(previous, current)
    # Tracking positions are ZXY, but calibration follows ZYX.
    lateral = cdist(previous[:, 1:] * scale[::-1], current[:, 1:] * scale[::-1])
    axial = np.abs(previous[:, 0, None] - current[None, :, 0]) * z_scale
    eligible = _assignment_eligibility(lateral, axial, lateral_limit, axial_limit, full_limit)
    if return_axial:
        return lateral, axial, eligible
    return lateral, eligible


def _spatial_assignment_edges(previous, current, scale, lateral_limit, axial_limit, z_scale, full_limit):
    """Enumerate an XY superset, then apply the native inclusive gates."""
    previous, current = _assignment_centers(previous, current)
    if not len(previous) or not len(current):
        empty_ids = np.empty(0, dtype=np.intp)
        empty_distances = np.empty(0)
        return empty_ids, empty_ids, empty_distances, empty_distances

    left_xy = previous[:, 1:] * scale[::-1]
    right_xy = current[:, 1:] * scale[::-1]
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
    row, col = candidates.row, candidates.col
    delta = left_xy[row] - right_xy[col]
    with np.errstate(under='ignore'):
        lateral = np.sqrt(delta[:, 0] * delta[:, 0] + delta[:, 1] * delta[:, 1])
    axial = np.abs(previous[row, 0] - current[col, 0]) * z_scale
    keep = _assignment_eligibility(lateral, axial, lateral_limit, axial_limit, full_limit)
    return row[keep], col[keep], lateral[keep], axial[keep]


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


def _improving_associations(costs, unmatched_cost):
    if not np.all(np.isfinite(costs)) or np.any(costs < 0):
        raise ValueError('Eligible association costs must be finite and nonnegative.')
    return costs / 2 - unmatched_cost < 0


def _assignment_components(n, m, row, col):
    """Group edge indices by connected components of the eligible bipartite graph."""
    graph = csr_matrix((np.ones(len(row), dtype=bool), (row, n + col)), shape=(n + m, n + m))
    _, component = connected_components(graph, directed=False, return_labels=True)
    edge_component = component[row]
    order = np.argsort(edge_component, kind='stable')
    boundaries = np.flatnonzero(np.diff(edge_component[order])) + 1
    return np.split(order, boundaries)


def _solve_assignment_components(components, row, col, costs, unmatched_cost):
    pairs = []
    for group in components:
        if len(group) == 1:
            edge = group[0]
            pairs.append((int(row[edge]), int(col[edge])))
            continue
        left, local_row = np.unique(row[group], return_inverse=True)
        right, local_col = np.unique(col[group], return_inverse=True)
        matrix = np.zeros((len(left), len(right)))
        eligible = np.zeros(matrix.shape, dtype=bool)
        matrix[local_row, local_col] = costs[group]
        eligible[local_row, local_col] = True
        pairs.extend((int(left[i]), int(right[j])) for i, j in assignment_pairs(matrix, eligible, unmatched_cost))
    return sorted(pairs)


def _component_assignment_pairs(n, m, row, col, costs, unmatched_cost):
    keep = _improving_associations(costs, unmatched_cost)
    if not np.any(keep):
        return []
    row, col, costs = row[keep], col[keep], costs[keep]
    components = _assignment_components(n, m, row, col)
    return _solve_assignment_components(components, row, col, costs, unmatched_cost)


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


def _assignment_distance_cost(lateral, axial, args, slices):
    """Normalize a calibrated displacement independently of the spatial gates."""
    lateral_limit = args['max_lateral_displacement']
    metric = args.get('distance_metric', 'lateral')
    if metric == 'euclidean':
        distance = np.hypot(lateral, axial) / lateral_limit
    elif metric == 'anisotropic' and slices != 1 and args['max_axial_displacement'] > 0:
        axial_limit = args['max_axial_displacement']
        distance = np.hypot(lateral / lateral_limit, axial / axial_limit) / np.sqrt(2.)
    else:
        distance = lateral / lateral_limit
    if args.get('distance_cost', 'linear') == 'squared':
        distance = distance ** 2
    return distance


def _native_pair_costs(lateral, axial, args, previous_raster, current_raster, previous_local, current_local,
                       row, col, slices):
    """Evaluate native costs only for eligible pairs, with one feature scan per raster pair."""
    weights = {name: weight for name, weight in args.get('cost_weights', {'distance': 1.}).items() if weight}
    scale = max(weights.values())
    total = sum(weight / scale for weight in weights.values())
    costs = np.zeros(lateral.shape)
    if 'distance' in weights:
        distance = _assignment_distance_cost(lateral, axial, args, slices)
        costs[:] = distance * ((weights['distance'] / scale) / total)
    if not costs.size or ('overlap' not in weights and 'size' not in weights):
        return costs

    if 'overlap' in weights:
        before_sizes, after_sizes, overlaps = compute_instance_overlaps(previous_raster, current_raster)
    else:
        before_sizes = np.bincount(previous_raster.ravel())
        after_sizes = np.bincount(current_raster.ravel())
    for k, (i, j) in enumerate(zip(row, col)):
        # COMB-01 stored positive IDs are one above logical local tracking IDs.
        a, b = previous_local[i] + 1, current_local[j] + 1
        if 'overlap' in weights:
            record = overlaps.get((a, b))
            agreement = 0.
            if record is not None:
                if args.get('overlap_metric', 'iou') == 'iou':
                    agreement = record['iou']
                else:
                    agreement = max(record['fraction_A'], record['fraction_B'])
            costs[k] += (1 - agreement) * ((weights['overlap'] / scale) / total)
        if 'size' in weights:
            u, v = before_sizes[a], after_sizes[b]
            costs[k] += (1 - min(u, v) / max(u, v)) * ((weights['size'] / scale) / total)
    return costs


def native_association_cost(lateral, eligible, args, previous_raster, current_raster, previous_local, current_local,
                            *, axial=None, slices=None):
    weights = args.get('cost_weights', {})
    row, col = np.nonzero(eligible) if weights.get('overlap') or weights.get('size') else ((), ())
    eligible_axial = None if axial is None else axial[eligible]
    costs = np.zeros(lateral.shape)
    costs[eligible] = _native_pair_costs(lateral[eligible], eligible_axial, args, previous_raster, current_raster,
                                        previous_local, current_local, row, col, slices)
    return costs



def _observation_assignment_pairs(previous_centers, centers, args, distances, previous_raster, raster,
                                  previous_local, current_local, slices):
    scale, lateral_limit, axial_limit, z_scale = distances
    geometry = (scale, lateral_limit, axial_limit, z_scale, args['max_displacement'])
    if args.get('solver', 'dense') == 'connected_components':
        edges = _spatial_assignment_edges(previous_centers, centers, *geometry)
        if edges is not None:
            row, col, lateral, axial = edges
            costs = _native_pair_costs(lateral, axial, args, previous_raster, raster,
                                       previous_local, current_local, row, col, slices)
            return _component_assignment_pairs(len(previous_local), len(current_local), row, col,
                                               costs, args['unmatched_cost'])

    lateral, axial, eligible = assignment_geometry(previous_centers, centers, *geometry, return_axial=True)
    costs = native_association_cost(lateral, eligible, args, previous_raster, raster, previous_local,
                                    current_local, axial=axial, slices=slices)
    return assignment_pairs(costs, eligible, args['unmatched_cost'])


def assignment_correspondence(observations, args, distances, *, slices=None):
    """Stream saved observations and return local-to-tracked logical label changes."""
    previous_ids = previous_centers = previous_raster = previous_local = None
    max_label = 0
    changes = []
    for current_ids, centers, raster, elapsed in observations:
        if previous_ids is None:
            identities = current_ids
            max_label = max(current_ids, default=0)
        else:
            pairs = _observation_assignment_pairs(previous_centers, centers, args, distances, previous_raster,
                                                  raster, previous_local, current_ids, slices)
            identities, max_label = assign_identities(previous_ids, current_ids, pairs, max_label)
        changes.append([[source, target] for source, target in zip(current_ids, identities) if source != target])
        previous_ids, previous_centers = identities, centers
        previous_raster, previous_local = raster, current_ids
    return changes
