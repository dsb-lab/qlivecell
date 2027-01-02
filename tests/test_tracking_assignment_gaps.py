from pathlib import Path
import numpy as np
import pytest
from qlivecell.celltrack.core.tracking.assignment import assignment_correspondence


@pytest.mark.parametrize('gap,seconds,times,chosen', [
    (0,None,[0,1,2],[[8,4]]), (1,None,[0,1,4],[[8,3]]),
    (1,3.,[0,1,4],[[8,4]]), (1,4.,[0,1,4],[[8,3]]),
])
def test_gap_elapsed_limit_and_no_invented_observation(gap, seconds, times, chosen):
    raster = np.zeros((1,1,1), dtype=np.uint16)
    obs = [([3],[[0,0,0]],raster,times[0]), ([],[],raster,times[1]), ([8],[[0,0,0]],raster,times[2])]
    args = dict(max_missing_observations=gap,gap_cost_penalty=.15,max_gap_seconds=seconds,max_displacement=None,
                max_lateral_displacement=4.,unmatched_cost=.4)
    assert assignment_correspondence(obs,args,((1.,1.),4.,0.,1.)) == [[],[],chosen]


def test_continuation_has_priority_over_gap_and_no_duplicate_id():
    raster = np.zeros((1,1,1), dtype=np.uint16)
    obs = [([3,5],[[0,0,0],[0,9,0]],raster,0.),([8],[[0,7,0]],raster,1.),([8],[[0,3.8,0]],raster,2.)]
    args = dict(max_missing_observations=1,gap_cost_penalty=.15,max_displacement=None,max_lateral_displacement=4.,unmatched_cost=.6)
    assert assignment_correspondence(obs,args,((1.,1.),4.,0.,1.)) == [[],[[8,5]],[[8,5]]]


@pytest.mark.parametrize('solver', ['dense', 'connected_components'])
def test_public_elapsed_motion_gap_reopens_without_inference(tmp_path, solver):
    import tifffile
    from qlivecell import cellSegTrack

    labels = np.zeros((4,1,9,20), np.uint16)
    for t,x in [(0,4),(1,6),(3,12)]:
        labels[t,0,3:6,x-1:x+2] = 9
    source = tmp_path / 'movie.ome.tif'
    tifffile.imwrite(source, labels, ome=True, photometric='minisblack', metadata={'axes':'TZYX'})
    destination = tmp_path / 'out'
    args = dict(method='lap',solver=solver,distance_units='px',z_th_units='planes',max_lateral_displacement=3.,
                max_axial_displacement=0.,unmatched_cost=.6,motion_model='constant_velocity',max_missing_observations=1,
                gap_cost_penalty=.15)
    acquisition = dict(elapsed_times_s=[0.,1.,2.,4.])
    tracker = cellSegTrack(source,str(destination),tracking_args=args,calibration=acquisition)
    tracker.import_segmentation(labels,axes='TZYX')
    tracker.track()
    destination = Path(tracker.path_to_save)
    tracked = np.stack([np.load(destination/f'{t}.npy') for t in range(4)])
    np.testing.assert_array_equal(labels > 0, tracked > 0)
    assert np.unique(tracked[tracked > 0]).size == 1
    import json
    resolved = json.loads((destination / 'metadata.json').read_text())['args']['track_args']
    assert resolved['gap_cost_penalty'] == .15
    reopened = cellSegTrack(source,str(destination),tracking_args=resolved,calibration=acquisition)
    reopened.load()
    assert reopened._seg_args['model'] is None



@pytest.mark.parametrize('solver', ['dense', 'connected_components'])
@pytest.mark.parametrize('metric,power,expected', [
    ('lateral', 'linear', 4), ('lateral', 'squared', 3),
    ('euclidean', 'linear', 4), ('euclidean', 'squared', 4),
    ('anisotropic', 'linear', 4), ('anisotropic', 'squared', 4),
])
def test_gap_score_uses_native_metric_and_power(solver, metric, power, expected):
    from qlivecell.celltrack.core.tracking.lap import track_lap
    from qlivecell.celltrack.core.tracking.tracking import fill_tracking_args

    args = fill_tracking_args(dict(
        method='lap', solver=solver, max_lateral_displacement=4., max_axial_displacement=2.,
        lateral_distance_units='um', axial_distance_units='um',
        unmatched_cost=.3, max_missing_observations=1, gap_cost_penalty=.1,
        distance_metric=metric, distance_cost=power,
    ))
    obs = [([3], [[0., 0., 0.]], None, 0.), ([], [], None, 1.),
           ([8], [[1., 1., 0.]], None, 2.)]
    assert track_lap(obs, args, ((1., 2.), 4., 2., 2.), n_z_planes=3) == [[], [], [[8, expected]]]


def test_zero_adjacent_distance_weight_requires_explicit_gap_scoring():
    import json
    from qlivecell.celltrack.core.tracking.tracking import fill_tracking_args

    args = dict(method='lap', max_lateral_displacement=4., max_axial_displacement=2.,
                unmatched_cost=.3, max_missing_observations=1, gap_cost_penalty=.15, cost_weights={'overlap': 1.})
    with pytest.raises(ValueError, match='Specify gap_distance_metric'):
        fill_tracking_args(args)
    resolved = fill_tracking_args(dict(args, gap_distance_metric='euclidean', gap_distance_cost='squared'))
    assert fill_tracking_args(json.loads(json.dumps(resolved))) == resolved
    with pytest.raises(ValueError, match='Gap-specific distance settings'):
        fill_tracking_args(dict(resolved, cost_weights={'distance': 1., 'overlap': 1.}))


GAP_SETTINGS = dict(method='lap', max_displacement=None, max_lateral_displacement=4.,
                    max_axial_displacement=2., unmatched_cost=.3,
                    max_missing_observations=1, gap_cost_penalty=0.)


@pytest.mark.parametrize('bad_penalty', [None, -1., True, np.inf, np.nan, 1j, '0', np.array(0.)])
def test_gap_penalty_is_a_finite_nonnegative_real(bad_penalty):
    from qlivecell.celltrack.core.tracking.lap import lap_arguments

    with pytest.raises(ValueError, match='gap_cost_penalty'):
        lap_arguments(dict(GAP_SETTINGS, gap_cost_penalty=bad_penalty))


def test_gap_penalty_is_required_only_when_enabled():
    from qlivecell.celltrack.core.tracking.lap import lap_arguments, track_lap

    settings = {name: value for name, value in GAP_SETTINGS.items() if name != 'gap_cost_penalty'}
    with pytest.raises(ValueError, match='Specify gap_cost_penalty'):
        lap_arguments(settings)
    with pytest.raises(ValueError, match='Specify gap_cost_penalty'):
        track_lap([], settings, ((1., 1.), 4., 2., 1.))
    del settings['max_missing_observations']
    assert 'gap_cost_penalty' not in lap_arguments(settings)
    assert 'gap_cost_penalty' not in lap_arguments(dict(settings, max_missing_observations=0))


@pytest.mark.parametrize('solver', ['dense', 'connected_components'])
@pytest.mark.parametrize('old_positions,new_positions', [([0], [0, 1]), ([0, 1], [0])])
def test_gap_abstains_when_either_endpoint_has_multiple_eligible_edges(solver, old_positions, new_positions):
    from qlivecell.celltrack.core.tracking.lap import lap_arguments, track_lap

    settings = lap_arguments(dict(GAP_SETTINGS, solver=solver))
    old_ids = list(range(3, 3 + len(old_positions)))
    new_ids = list(range(8, 8 + len(new_positions)))
    stream = [(old_ids, [[0, x, 0] for x in old_positions], None, None), ([], [], None, None),
              (new_ids, [[0, x, 0] for x in new_positions], None, None)]
    expected = [[local_id, max(old_ids) + index] for index, local_id in enumerate(new_ids, start=1)]
    assert track_lap(stream, settings, ((1., 1.), 4., 2., 1.)) == [[], [], expected]


@pytest.mark.parametrize('solver', ['dense', 'connected_components'])
@pytest.mark.parametrize('missing_limit,position,penalty,should_resume', [
    (1, 0., 0., False),
    (2, 0., 0., True),
    (2, 4.01, 0., False),
    (2, 0., .6, False),
])
def test_gap_bounds_stay_fixed_and_nonmatch_equality_abstains(solver, missing_limit, position, penalty, should_resume):
    from qlivecell.celltrack.core.tracking.lap import lap_arguments, track_lap

    settings = lap_arguments(dict(GAP_SETTINGS, solver=solver, max_missing_observations=missing_limit,
                                  gap_cost_penalty=penalty, distance_cost='squared'))
    stream = [([3], [[0, 0, 0]], None, 0.), ([], [], None, 2.), ([], [], None, 4.),
              ([8], [[0, position, 0]], None, 12.)]
    assert track_lap(stream, settings, ((1., 1.), 4., 2., 1.)) == [[], [], [], [[8, 3 if should_resume else 4]]]


@pytest.mark.parametrize('solver', ['dense', 'connected_components'])
@pytest.mark.parametrize('mixed_metric', ['euclidean', 'anisotropic'])
def test_gap_only_metric_respects_mixed_units_and_roundtrips(solver, mixed_metric):
    import json
    from qlivecell.celltrack.core.tracking.lap import lap_arguments, lap_distances, track_lap

    args = lap_arguments(dict(GAP_SETTINGS, solver=solver, cost_weights={'distance': 0., 'size': 1.},
                              gap_distance_metric=mixed_metric, gap_distance_cost='squared',
                              lateral_distance_units='um', axial_distance_units='planes'))
    assert lap_arguments(json.loads(json.dumps(args))) == args
    if mixed_metric == 'euclidean':
        with pytest.raises(ValueError, match='matching lateral and axial units'):
            lap_distances((3., 1., 2.), args, 3)
    else:
        calibration = lap_distances((3., 1., 2.), args, 3)
        stream = [([3], [[0, 0, 0]], None, None), ([], [], None, None), ([8], [[1, 1, 0]], None, None)]
        assert track_lap(stream, args, calibration, n_z_planes=3) == [[], [], [[8, 3]]]


@pytest.mark.parametrize('bad_time', [True, 1j, np.nan, 0.])
def test_duration_uses_same_elapsed_validation_even_with_last_position(bad_time):
    from qlivecell.celltrack.core.tracking.lap import lap_arguments, track_lap

    settings = lap_arguments(dict(GAP_SETTINGS, max_gap_seconds=4.))
    stream = [([3], [[0, 0, 0]], None, 0.), ([], [], None, bad_time), ([8], [[0, 0, 0]], None, 4.)]
    with pytest.raises(ValueError, match='Time-limited gap reconnection'):
        track_lap(stream, settings, ((1., 1.), 4., 2., 1.))


@pytest.mark.parametrize('solver', ['dense', 'connected_components'])
def test_resumed_velocity_uses_last_real_center_across_the_gap(solver):
    from qlivecell.celltrack.core.tracking.lap import lap_arguments, track_lap

    settings = lap_arguments(dict(GAP_SETTINGS, solver=solver, motion_model='constant_velocity', max_gap_seconds=3.))
    stream = [([3], [[0, 0, 0]], None, 0.), ([8], [[0, 2, 0]], None, 1.),
              ([], [], None, 2.), ([9], [[0, 8, 0]], None, 4.), ([10], [[0, 14, 0]], None, 7.)]
    assert track_lap(stream, settings, ((1., 1.), 4., 2., 1.)) == [[], [[8, 3]], [], [[9, 3]], [[10, 3]]]


@pytest.mark.parametrize('name,option', [
    ('gap_distance_metric', 'euclidean'), ('gap_distance_cost', 'squared'),
])
@pytest.mark.parametrize('container', [
    lambda option: np.array(option),
    lambda option: np.array([option]),
    lambda option: np.array([option, option]),
    lambda option: [option],
    lambda option: True,
    lambda option: 1,
    lambda option: None,
])
def test_gap_specific_option_requires_string(name, option, container):
    from qlivecell.celltrack.core.tracking.tracking import fill_tracking_args

    args = dict(method='lap', max_lateral_displacement=4., max_axial_displacement=2.,
                unmatched_cost=.3, max_missing_observations=1, gap_cost_penalty=.15,
                cost_weights={'overlap': 1.}, gap_distance_metric='euclidean',
                gap_distance_cost='squared')
    args[name] = container(option)
    with pytest.raises(ValueError, match=f'Specify {name}'):
        fill_tracking_args(args)
