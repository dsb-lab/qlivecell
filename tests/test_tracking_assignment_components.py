"""Independent objective and native geometry controls for the component solver."""
from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from qlivecell.celltrack.core.tracking import assignment
from qlivecell.celltrack.core.tracking.tracking import fill_tracking_args


def score(pairs, cost, unmatched):
    return sum(Fraction.from_float(float(cost[i, j]) / 2 - unmatched) for i, j in pairs)


def optimum(cost, eligible, unmatched):
    n, m = cost.shape
    best = None
    for target in product(range(-1, m), repeat=n):
        edges = [(i, j) for i, j in enumerate(target) if j >= 0]
        if len({j for _, j in edges}) < len(edges):
            continue
        if any(not eligible[i, j] or float(cost[i, j]) / 2 >= unmatched for i, j in edges):
            continue
        value = score(edges, cost, unmatched)
        if best is None or value < best:
            best = value
    return best


@pytest.mark.parametrize('shape', [(0, 3), (3, 0), (1, 1), (2, 2), (2, 3), (3, 2)])
def test_exhaustive_discrete_minimum(shape):
    # -1 is forbidden, 0 and 1 improve the objective, and 2 equals the cost of two unmatched endpoints.
    for values in product((-1., 0., 1., 2.), repeat=np.prod(shape)):
        matrix = np.array(values).reshape(shape)
        eligible = matrix >= 0
        row, col = np.nonzero(eligible)
        links = assignment._component_assignment_pairs(*shape, row, col, matrix[row, col], 1.)
        assert all(eligible[i, j] for i, j in links)
        assert len(links) == len({i for i, _ in links}) == len({j for _, j in links})
        assert score(links, matrix, 1.) == optimum(matrix, eligible, 1.)


@pytest.mark.parametrize('unit', [np.nextafter(0., 1.), 1e-300, 1e-100, 1., 1e100, 1e300, np.finfo(float).max / 3])
@pytest.mark.parametrize('pattern', ['unequal', 'near_tie', 'upper_boundary'])
def test_floating_ranges_against_dense_reference(unit, pattern):
    if pattern == 'unequal':
        matrix = np.array([[0., .125, 1.], [1., 0., 1.]]) * unit
    elif pattern == 'near_tie':
        matrix = np.array([[.25, np.nextafter(.25, 0.)], [.25, .25]]) * unit
    else:
        matrix = np.array([[np.nextafter(2 * unit, 0.), 2 * unit]])
    eligible = np.ones(matrix.shape, dtype=bool)
    row, col = np.nonzero(eligible)
    dense = assignment.assignment_pairs(matrix, eligible, unit)
    links = assignment._component_assignment_pairs(*matrix.shape, row, col, matrix[row, col], unit)
    assert score(links, matrix, unit) == score(dense, matrix, unit)


@pytest.mark.parametrize('seed,full', product(range(16), [None, 2.5]))
def test_anisotropic_candidates_equal_dense(seed, full):
    rng = np.random.default_rng(seed)
    previous = rng.uniform(-5., 5., (31, 3))
    current = rng.uniform(-5., 5., (23, 3))
    args = ((.3, .7), 2.5, 3., 1.8, full)
    lateral, axial, eligible = assignment.assignment_geometry(previous, current, *args, return_axial=True)
    row, col, l, z = assignment._spatial_assignment_edges(previous, current, *args)
    assert set(zip(row, col)) == set(zip(*np.nonzero(eligible)))
    np.testing.assert_array_equal(l, lateral[row, col])
    np.testing.assert_array_equal(z, axial[row, col])


@pytest.mark.parametrize('step', [1., np.nextafter(1., 0.), np.nextafter(1., 2.), 1e-165, 1e153])
def test_exact_boundaries_follow_native_arithmetic(step):
    previous = [[0., 0., 0.]]
    current = [[0., step, 0.], [step, 0., 0.]]
    args = ((2., 1.), 1., 1., 1., 1.)
    lateral, axial, eligible = assignment.assignment_geometry(previous, current, *args, return_axial=True)
    row, col, l, z = assignment._spatial_assignment_edges(previous, current, *args)
    np.testing.assert_array_equal(col, np.nonzero(eligible)[1])
    np.testing.assert_array_equal(l, lateral[row, col])
    np.testing.assert_array_equal(z, axial[row, col])


@pytest.mark.parametrize('radius,scale', [(1e-180, (1., 1.)), (1., (1e155, 1e155))])
def test_extreme_geometry_uses_dense_fallback(radius, scale):
    previous = [[0., 1., 1.]]
    current = [[0., 2., 1.]]
    geometry = (scale, radius, 0., 1.)
    assert assignment._spatial_assignment_edges(previous, current, *geometry, None) is None
    options = dict(max_displacement=None, unmatched_cost=.3, max_lateral_displacement=radius)
    dense = assignment._observation_assignment_pairs(previous, current, options, geometry, None, None,
                                                      [1], [2], 1)
    components = assignment._observation_assignment_pairs(previous, current, dict(options, solver='connected_components'),
                                                           geometry, None, None, [1], [2], 1)
    assert components == dense


def test_pruning_equality_disconnects_independent_groups(monkeypatch):
    sizes = []
    actual = assignment._assignment_components

    def inspect(n, m, row, col):
        groups = actual(n, m, row, col)
        sizes.extend(map(len, groups))
        return groups

    monkeypatch.setattr(assignment, '_assignment_components', inspect)
    row, col = np.array([0, 0, 1]), np.array([0, 1, 1])
    costs = np.array([.125, .5, .25])
    assert assignment._component_assignment_pairs(2, 2, row, col, costs, .25) == [(0, 0), (1, 1)]
    assert sizes == [1, 1]


@pytest.mark.parametrize('metric,power', product(('lateral', 'euclidean', 'anisotropic'), ('linear', 'squared')))
@pytest.mark.parametrize('feature', ['distance', 'iou', 'relative', 'size', 'mixed'])
def test_components_reuse_native_features_and_work_with_empty_observations(metric, power, feature, monkeypatch):
    masks = np.zeros((3, 3, 10, 12), dtype=np.uint16)
    masks[0, :2, 2:5, 2:5] = 4
    masks[0, 1, 7:9, 8:10] = 7
    masks[1, 1:3, 3:6, 2:5] = 5
    masks[1, 1, 7:9, 8:10] = 3
    labels = [[3, 6], [4, 2], []]
    centers = [[[.5, 3., 3.], [1., 8.5, 7.5]], [[1.5, 3., 4.], [1., 8.5, 7.5]], []]
    observations = list(zip(labels, centers, masks, [None] * 3))
    weights = {'distance': 1.}
    if feature in ('iou', 'relative'):
        weights = {'overlap': 1.}
    elif feature == 'size':
        weights = {'size': 1.}
    elif feature == 'mixed':
        weights = {'distance': .6, 'overlap': .25, 'size': .15}
    args = dict(cost_weights=weights, max_displacement=5., unmatched_cost=.4,
                max_lateral_displacement=4., max_axial_displacement=3.)
    if weights.get('distance'):
        args.update(distance_metric=metric, distance_cost=power)
    if weights.get('overlap'):
        args['overlap_metric'] = 'relative' if feature == 'relative' else 'iou'
    geometry = ((.45, .8), 4., 3., 2.)
    dense = assignment.assignment_correspondence(observations, args, geometry, slices=3)
    calls = []
    overlap = assignment.compute_instance_overlaps

    def inspect(a, b):
        calls.append(1)
        return overlap(a, b)

    monkeypatch.setattr(assignment, 'compute_instance_overlaps', inspect)
    accelerated = assignment.assignment_correspondence(observations, dict(args, solver='connected_components'), geometry, slices=3)
    assert accelerated == dense
    assert len(calls) == int(bool(weights.get('overlap')))


def test_solver_is_validated_and_round_trips_with_inactive_distance():
    args = dict(method='assignment', max_lateral_displacement=4., max_axial_displacement=1.,
                unmatched_cost=.3, cost_weights={'size': 1.})
    assert 'solver' not in fill_tracking_args(args)
    resolved = fill_tracking_args(dict(args, solver='connected_components'))
    assert resolved['solver'] == 'connected_components'
    assert fill_tracking_args(resolved) == resolved
    with pytest.raises(ValueError, match='connected_components'):
        fill_tracking_args(dict(args, solver='sparse'))
