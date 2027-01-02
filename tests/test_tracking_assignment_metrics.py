import json
from pathlib import Path
from itertools import product

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.tracking.assignment import (
    assignment_correspondence, assignment_distances, assignment_geometry, native_association_cost,
)
from qlivecell.celltrack.core.tracking.tracking import fill_tracking_args


def settings(**overrides):
    args = dict(method='assignment', max_lateral_displacement=4., max_axial_displacement=6.,
                unmatched_cost=.3)
    args.update(overrides)
    return fill_tracking_args(args)


@pytest.mark.parametrize('metric,power', product(('lateral', 'euclidean', 'anisotropic'), ('linear', 'squared')))
def test_calibrated_metric_against_independent_reference(metric, power):
    # Centers are fractional ZXY coordinates. Native spacing is ZYX.
    previous = [[.25, 4., 5.]]
    current = [[.25, 8., 7.], [1.25, 4., 5.], [1.75, 4., 5.], [3.25, 4., 5.]]
    voxel_size = (2., .5, .75)
    args = settings(distance_metric=metric, distance_cost=power)
    scale, r_xy, r_z, z_scale = assignment_distances(voxel_size, args, 5)
    lateral, axial, eligible = assignment_geometry(previous, current, scale, r_xy, r_z, z_scale,
                                                   return_axial=True)
    np.testing.assert_array_equal(eligible, np.ones((1, 4), dtype=bool))
    physical_lateral = np.array([np.sqrt(10.), 0., 0., 0.])
    physical_axial = np.array([0., 2., 3., 6.])
    expected = {
        'lateral': physical_lateral / 4.,
        'euclidean': np.sqrt(physical_lateral**2 + physical_axial**2) / 4.,
        'anisotropic': np.sqrt(((physical_lateral / 4.)**2 + (physical_axial / 6.)**2) / 2.),
    }[metric]
    if power == 'squared':
        expected = expected ** 2
    actual = native_association_cost(lateral, eligible, args, None, None, [0], range(4), axial=axial, slices=5)
    np.testing.assert_allclose(actual[0], expected, atol=1e-15, rtol=0.)
    if metric == 'euclidean':
        assert actual[0, -1] > 1.


@pytest.mark.parametrize('slices,tolerance', [(1, 2.), (1, 0.), (3, 0.)])
@pytest.mark.parametrize('power', ['linear', 'squared'])
def test_anisotropic_reduces_to_lateral_when_axial_information_is_absent(slices, tolerance, power):
    lateral = np.array([[0., 2., 4.]])
    eligible = np.ones(lateral.shape, dtype=bool)
    args = settings(max_axial_displacement=tolerance, distance_metric='anisotropic', distance_cost=power)
    actual = native_association_cost(lateral, eligible, args, None, None, [0], [1, 2, 3],
                                     axial=np.zeros_like(lateral), slices=slices)
    expected = lateral / 4.
    if power == 'squared':
        expected = expected ** 2
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('metric', ['lateral', 'euclidean', 'anisotropic'])
def test_inclusive_gates_do_not_depend_on_the_cost_metric(metric):
    args = settings(distance_metric=metric, max_axial_displacement=3., max_displacement=5.)
    geometry = assignment_distances((1., 1., 1.), args, 8)
    before = [[0., 0., 0.]]
    after = [[3., 4., 0.], [3.01, 4., 0.], [3., 4.01, 0.], [0., 4., 0.]]
    l, z, eligible = assignment_geometry(before, after, *geometry, args['max_displacement'], return_axial=True)
    np.testing.assert_array_equal(eligible, [[True, False, False, True]])
    costs = native_association_cost(l, eligible, args, None, None, [0], range(4), axial=z, slices=8)
    np.testing.assert_array_equal(costs[0, 1:3], [0., 0.])


@pytest.mark.parametrize('units', [('um', 'planes'), ('px', 'um')])
def test_euclidean_requires_common_units_only_when_axial_contributes(units):
    args = settings(distance_metric='euclidean', distance_units=units[0], z_th_units=units[1])
    with pytest.raises(ValueError, match='Euclidean distance_metric requires matching'):
        assignment_distances((2.5, .6, .9), args, 3)
    assignment_distances((None, .6, .9), args, 1)
    assignment_distances((2.5, .6, .9), dict(args, max_axial_displacement=0.), 3)
    unequal = settings(distance_metric='anisotropic', distance_units=units[0], z_th_units=units[1])
    scale, r_xy, r_z, z_scale = assignment_distances((2.5, .6, .9), unequal, 3)
    l, z, eligible = assignment_geometry([[0., 0., 0.]], [[1., 2., 0.]], scale, r_xy, r_z, z_scale,
                                          return_axial=True)
    cost = native_association_cost(l, eligible, unequal, None, None, [0], [1], axial=z, slices=3)
    expected = np.sqrt(((2 * scale[1] / r_xy)**2 + (z_scale / r_z)**2) / 2)
    assert cost[0, 0] == pytest.approx(expected)


@pytest.mark.parametrize('weights', [{'size': 1.}, {'distance': 0., 'overlap': 1.}])
def test_distance_metric_is_absent_when_distance_is_disabled(weights):
    resolved = settings(cost_weights=weights)
    assert 'distance_metric' not in resolved
    assert 'distance_cost' not in resolved
    assert fill_tracking_args(json.loads(json.dumps(resolved))) == resolved
    with pytest.raises(ValueError, match='distance_metric requires a positive distance weight'):
        settings(cost_weights=weights, distance_metric='lateral')


def test_unknown_distance_metric_raises():
    with pytest.raises(ValueError, match='distance_metric must be lateral, euclidean or anisotropic'):
        settings(distance_metric='manhattan')


@pytest.mark.parametrize('metric,slices', [('euclidean', 3), ('anisotropic', 3), ('anisotropic', 1)])
@pytest.mark.parametrize('solver', [None, 'dense', 'connected_components'], ids=['None', 'dense', 'components'])
def test_public_mixed_metrics_reuse_saved_settings(tmp_path, metric, slices, solver):
    labels = np.zeros((4, slices, 14, 17), np.uint16)
    labels[0, :, 3:6, 2:6] = 15
    labels[0, 0, 9:12, 12:15] = 81
    labels[1, :, 3:6, 3:7] = 81
    labels[1, 0, 9:12, 11:15] = 15
    labels[3, :, 3:6, 3:7] = 81
    source = tmp_path / 'source.ome.tif'
    tifffile.imwrite(source, labels, photometric='minisblack', ome=True,
                     metadata={'axes': 'TZYX', 'PhysicalSizeZ': 2.5, 'PhysicalSizeY': .5, 'PhysicalSizeX': .8})
    raw = source.read_bytes()
    options = dict(distance_metric=metric, distance_cost='squared',
                   cost_weights={'distance': .65, 'overlap': .25, 'size': .1})
    if solver is not None:
        options['solver'] = solver
    experiment = cellSegTrack(source, str(tmp_path / 'output'), tracking_args=settings(**options))
    initial = experiment.import_segmentation(labels, axes='TZYX')
    metadata_path = tmp_path / 'output' / 'metadata.json'
    metadata = metadata_path.read_bytes()
    args = json.loads(metadata)['args']['track_args']
    assert args.get('solver') == solver
    assert fill_tracking_args(args) == args
    experiment.track()
    output = Path(experiment.path_to_save)
    observed = np.stack([np.load(output / f'{t}.npy') for t in range(4)])
    expected = np.zeros_like(labels)
    for t, mapping in enumerate([{15: 1, 81: 2}, {81: 1, 15: 2}, {}, {81: 3}]):
        for key, value in mapping.items():
            expected[t][labels[t] == key] = value
    np.testing.assert_array_equal(observed, expected)
    reopened = cellSegTrack(source, str(output), tracking_args=args)
    reopened.load()
    assert reopened._seg_args['model'] is None
    assert reopened.metadata.args['track_args'] == args
    assert metadata_path.read_bytes() == metadata
    replay = cellSegTrack(source, str(tmp_path / 'replay'), tracking_args=reopened.metadata.args['track_args'])
    assert replay.import_segmentation(labels, axes='TZYX') == initial
    replay.track()
    replay_result = Path(replay.path_to_save)
    for t in range(4):
        assert (replay_result / f'{t}.npy').read_bytes() == (output / f'{t}.npy').read_bytes()
    assert source.read_bytes() == raw


def test_squared_euclidean_cost_changes_the_link_after_axial_eligibility():
    observations = [([8], [[0., 0., 0.]], None, None),
                    ([1, 2], [[2., .2, 0.], [0., .8, 0.]], None, None)]
    args = settings(distance_metric='euclidean', distance_cost='squared')
    geometry = assignment_distances((2., 1., 1.), args, 3)
    changes = assignment_correspondence(observations, args, geometry, slices=3)
    assert changes == [[], [[1, 9], [2, 8]]]
