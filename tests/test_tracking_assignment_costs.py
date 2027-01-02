from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.tracking.assignment import assignment_arguments, native_association_cost
from qlivecell.celltrack.core.tracking.tracking import check_tracking_args, fill_tracking_args


@pytest.mark.parametrize('metric,overlap_cost', [('iou',.75),('relative',.5)])
def test_exact_costs_in_native_volume(metric, overlap_cost):
    a = np.array([[[1,1,0]],[[1,0,0]]],np.uint16)
    b = np.array([[[2,0,2]],[[0,0,0]]],np.uint16)
    args = dict(cost_weights={'distance':2.,'overlap':1.,'size':1.}, max_lateral_displacement=4.,
                overlap_metric=metric, distance_cost='squared')
    cost = native_association_cost(np.array([[2.]]), np.array([[True]]), args, a, b, [0], [1])
    assert cost[0,0] == pytest.approx((.5+overlap_cost+1/3)/4)


@pytest.mark.parametrize('weights', [{}, {'distance':-1.}, {'size':False}, {'shape':1.}, {'overlap':np.nan}, {'size':0.}])
def test_invalid_cost_weights(weights):
    with pytest.raises(ValueError):
        assignment_arguments(dict(method='assignment', max_lateral_displacement=8., max_axial_displacement=3.,
                                  unmatched_cost=.3, cost_weights=weights))


def assignment_settings(**options):
    args = dict(method='assignment', max_lateral_displacement=6., max_axial_displacement=0.,
                unmatched_cost=.32, distance_units='px', z_th_units='planes')
    args.update(options)
    return args


@pytest.mark.parametrize('options,cost_options', [
    ({}, {'distance_cost': 'linear'}),
    ({'cost_weights': {'distance': 2., 'overlap': 0.}}, {'distance_cost': 'linear'}),
    ({'cost_weights': {'overlap': 2.}}, {'overlap_metric': 'iou'}),
    ({'cost_weights': {'overlap': 2.}, 'overlap_metric': 'relative'}, {'overlap_metric': 'relative'}),
    ({'cost_weights': {'size': 2.}}, {}),
    ({'cost_weights': {'distance': 0., 'overlap': 0., 'size': 1.}}, {}),
    ({'cost_weights': {'distance': 1., 'size': 1.}, 'distance_cost': 'squared'}, {'distance_cost': 'squared'}),
    ({'cost_weights': {'overlap': 1., 'size': 1.}}, {'overlap_metric': 'iou'}),
    ({'cost_weights': {'distance': 1., 'overlap': 2., 'size': 1.},
      'overlap_metric': 'relative'}, {'distance_cost': 'linear', 'overlap_metric': 'relative'}),
])
def test_resolved_cost_options_round_trip(options, cost_options):
    args = assignment_settings(**options)
    original = deepcopy(args)
    resolved = fill_tracking_args(args)
    assert args == original
    if 'distance_cost' in cost_options:
        cost_options = dict(cost_options, distance_metric='lateral')
    assert {key: resolved[key] for key in ('distance_metric', 'distance_cost', 'overlap_metric')
            if key in resolved} == cost_options
    assert resolved['cost_weights'] == args.get('cost_weights', {'distance': 1.})
    assert fill_tracking_args(resolved) == resolved
    assert fill_tracking_args(json.loads(json.dumps(resolved))) == resolved


@pytest.mark.parametrize('weights,option,value,match', [
    ({'size': 1.}, 'distance_cost', 'linear', 'distance_cost requires a positive distance weight'),
    ({'distance': 0., 'size': 1.}, 'distance_cost', 'squared', 'distance_cost requires a positive distance weight'),
    ({'distance': 1.}, 'overlap_metric', 'iou', 'overlap_metric requires a positive overlap weight'),
    ({'size': 1., 'overlap': 0.}, 'overlap_metric', 'relative', 'overlap_metric requires a positive overlap weight'),
    ({'distance': 1.}, 'distance_cost', 'cubic', 'distance_cost must be linear or squared'),
    ({'overlap': 1.}, 'overlap_metric', None, 'overlap_metric must be iou or relative'),
])
def test_explicit_incompatible_cost_options_raise(weights, option, value, match):
    with pytest.raises(ValueError, match=match):
        fill_tracking_args(assignment_settings(cost_weights=weights, **{option: value}))


@pytest.mark.parametrize('slices,options,cost_options', [
    (1, {'cost_weights': {'distance': .25, 'overlap': .60, 'size': .15},
         'distance_cost': 'squared', 'overlap_metric': 'relative'},
     {'distance_cost': 'squared', 'overlap_metric': 'relative'}),
    (3, {'cost_weights': {'overlap': .75, 'size': .25}}, {'overlap_metric': 'iou'}),
    (3, {'cost_weights': {'distance': .25, 'size': .75}}, {'distance_cost': 'linear'}),
])
def test_mixed_costs_reuse_saved_settings_and_preserve_correspondence(tmp_path, slices, options, cost_options):
    external = np.zeros((3, slices, 14, 18), dtype=np.uint16)
    external[0, :, 3:5, 2:12] = 11
    external[0, :, 9:11, 13:16] = 77
    # The left cell shrinks and the external IDs are exchanged. A new small
    # detection is closer to its previous centroid but is outside its old mask.
    external[1, :, 3:5, 2:7] = 77
    external[1, :, 9:11, 13:16] = 11
    external[1, :, 2:3, 6:8] = 700
    external[2, :, 3:5, 2:7] = 901
    external[2, :, 9:11, 13:16] = 3
    external[2, :, 2:3, 6:8] = 25
    original = external.copy()
    source = tmp_path / 'acquisition.ome.tif'
    tifffile.imwrite(source, np.where(external, 100, 2).astype(np.uint16), ome=True,
                     photometric='minisblack', metadata={'axes': 'TZYX'})
    source_bytes = source.read_bytes()

    destination = tmp_path / 'mixed'
    tracker = cellSegTrack(source, str(destination), tracking_args=assignment_settings(**options))
    mapping = tracker.import_segmentation(external, axes='TZYX')
    assert mapping == [{11: 1, 77: 2}, {11: 3, 77: 4, 700: 5}, {3: 6, 25: 7, 901: 8}]
    metadata_path = destination / 'metadata.json'
    metadata_bytes = metadata_path.read_bytes()
    saved_args = json.loads(metadata_bytes)['args']['track_args']
    assert saved_args['cost_weights'] == options['cost_weights']
    if 'distance_cost' in cost_options:
        cost_options = dict(cost_options, distance_metric='lateral')
    assert {key: saved_args[key] for key in ('distance_metric', 'distance_cost', 'overlap_metric')
            if key in saved_args} == cost_options

    tracker.track()
    destination = Path(tracker.path_to_save)
    tracked = np.stack([np.load(destination / f'{t}.npy') for t in range(3)])
    # Compare every original object mask and its tracked ID, including the
    # continued identities after two observations use exchanged local labels.
    expected = np.zeros_like(external)
    for t, identities in enumerate([{11: 1, 77: 2}, {77: 1, 11: 2, 700: 3}, {901: 1, 3: 2, 25: 3}]):
        for external_id, stored_id in identities.items():
            expected[t][external[t] == external_id] = stored_id
    np.testing.assert_array_equal(tracked, expected)
    assert metadata_path.read_bytes() == metadata_bytes

    reopened = cellSegTrack(source, str(destination), tracking_args=saved_args)
    reopened.load()
    assert reopened._seg_args['model'] is None
    assert reopened.metadata.args['track_args'] == saved_args
    assert metadata_path.read_bytes() == metadata_bytes
    assert [int(cell.label) for cell in reopened.jitcells] == [0, 1, 2]
    for cell in reopened.jitcells:
        expected_times = [0, 1, 2] if cell.label < 2 else [1, 2]
        assert list(cell.times) == expected_times

    repeated = tmp_path / 'repeated'
    tracker = cellSegTrack(source, str(repeated), tracking_args=reopened.metadata.args['track_args'])
    assert tracker.import_segmentation(external, axes='TZYX') == mapping
    tracker.track()
    repeated = Path(tracker.path_to_save)
    assert (repeated / 'metadata.json').read_bytes() == metadata_bytes
    for t in range(3):
        assert (repeated / f'{t}.npy').read_bytes() == (destination / f'{t}.npy').read_bytes()
    np.testing.assert_array_equal(external, original)
    assert source.read_bytes() == source_bytes


@pytest.mark.parametrize('solver', ['dense', 'connected_components'])
def test_lap_alias_saved_metadata_and_reuse(tmp_path, solver):
    labels = np.zeros((3, 2, 12, 14), dtype=np.uint16)
    labels[0, 0, 2:5, 2:5] = 10
    labels[0, 1, 8:11, 9:12] = 30
    labels[1, 1, 2:5, 3:6] = 60
    labels[1, 1, 8:11, 9:12] = 20
    labels[2, 1, 2:5, 3:6] = 70
    source = tmp_path / 'input.ome.tif'
    tifffile.imwrite(source, labels, ome=True, photometric='minisblack', metadata={'axes': 'TZYX'})
    source_bytes = source.read_bytes()
    options = assignment_settings(
        solver=solver, max_axial_displacement=1., unmatched_cost=.45, distance_metric='anisotropic',
        cost_weights={'distance': .6, 'overlap': .3, 'size': .1},
    )

    rasters = []
    for method in ('lap', 'assignment'):
        destination = tmp_path / method
        args = dict(options, method=method)
        tracker = cellSegTrack(source, str(destination), tracking_args=args)
        tracker.import_segmentation(labels, axes='TZYX')
        tracker.track()
        destination = Path(tracker.path_to_save)
        metadata_path = destination / 'metadata.json'
        metadata = json.loads(metadata_path.read_bytes())
        resolved = fill_tracking_args(args)
        assert args['method'] == method
        assert resolved['method'] == 'lap'
        assert metadata['args']['track_args'] == resolved
        assert fill_tracking_args(json.loads(json.dumps(resolved))) == resolved
        tracked = np.stack([np.load(destination / f'{t}.npy') for t in range(3)])
        np.testing.assert_array_equal(tracked > 0, labels > 0)
        rasters.append([(destination / f'{t}.npy').read_bytes() for t in range(3)])

    assert rasters[0] == rasters[1]
    # Reconstruct a metadata record from before the public rename.
    resolved['method'] = 'assignment'
    # No component solver had been integrated under the old method name.
    del resolved['solver']
    del resolved['distance_metric']
    metadata['args']['track_args'] = resolved
    metadata_path.write_text(json.dumps(metadata))
    legacy_bytes = metadata_path.read_bytes()
    reopened = cellSegTrack(source, str(destination), tracking_args=metadata['args']['track_args'])
    reopened.load()
    assert reopened.metadata.args['track_args']['method'] == 'assignment'
    assert reopened._seg_args['model'] is None
    assert reopened._track_args['method'] == 'lap'
    assert metadata_path.read_bytes() == legacy_bytes
    assert [(int(cell.label), list(cell.times)) for cell in reopened.jitcells] == [(0, [0, 1, 2]), (1, [0, 1])]
    assert source.read_bytes() == source_bytes


@pytest.mark.parametrize('solver', ['components', 'sparse', None])
def test_unsupported_lap_solver_names(solver):
    with pytest.raises(ValueError, match="'dense' or 'connected_components'"):
        fill_tracking_args(assignment_settings(method='lap', solver=solver))


def test_legacy_tracking_defaults():
    args = {}
    check_tracking_args(args)
    assert fill_tracking_args(args) == dict(
        method='greedy', distance_th=7.5, distance_th_units='um', z_th=2., z_th_units='um',
    )
    assert fill_tracking_args({'method': 'hungarian'}) == dict(
        method='hungarian', distance_units='um', z_th=2., z_th_units='um',
        cost_attributes=['distance', 'volume', 'shape'], cost_ratios=[.6, .2, .2],
    )
