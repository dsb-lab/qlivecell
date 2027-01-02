from pathlib import Path
import numpy as np
import pytest
from qlivecell.celltrack.core.tracking.assignment import assignment_correspondence


def observations(times, centers=(0, 2, 8)):
    for i, (t, x) in enumerate(zip(times, centers)):
        yield [i + 1], [[0.,x,0.]], np.zeros((1,1,1), dtype=np.uint16), t


def test_irregular_sampling_uses_seconds():
    args = dict(motion_model='constant_velocity', max_displacement=None,
                max_lateral_displacement=4., unmatched_cost=.6)
    distances = (1., 1.), 4., 0., 1.
    assert assignment_correspondence(observations([0.,1.,4.]), args, distances) == [[],[[2,1]],[[3,1]]]
    args['motion_model'] = 'last'
    assert assignment_correspondence(observations([0.,1.,4.]), args, distances) == [[],[[2,1]],[[3,2]]]


@pytest.mark.parametrize('times', [[None,1.,2.],[0.,0.,1.],[0.,np.inf,2.]])
def test_motion_requires_valid_elapsed_acquisition_times(times):
    args = dict(motion_model='constant_velocity', max_displacement=None,
                max_lateral_displacement=4., unmatched_cost=.6)
    with pytest.raises(ValueError,match='elapsed acquisition times'):
        assignment_correspondence(observations(times), args, ((1.,1.),4.,0.,1.))


@pytest.mark.parametrize('solver', ['dense', 'connected_components'])
@pytest.mark.parametrize('metric', ['lateral', 'euclidean', 'anisotropic'])
def test_public_motion_uses_configured_metric_and_solver(tmp_path, metric, solver):
    import json
    import tifffile

    from qlivecell import cellSegTrack

    labels = np.zeros((3, 5, 12, 16), dtype=np.uint16)
    labels[0, 0, 3:6, 2:5] = 18
    labels[1, 1, 3:6, 3:6] = 29
    # The predicted center is in Z plane 3, one plane from the last detection.
    # Position is deliberately two planes from the last actual detection.
    labels[2, 4, 3:6, 5:8] = 43
    source = tmp_path / 'movie.ome.tif'
    tifffile.imwrite(source, labels, ome=True, photometric='minisblack', metadata={'axes': 'TZYX'})
    settings = dict(
        method='lap', solver=solver, distance_metric=metric, distance_cost='squared',
        max_lateral_displacement=2., max_axial_displacement=3., unmatched_cost=.3,
        distance_units='um', z_th_units='um', motion_model='constant_velocity',
    )
    calibration = dict(voxel_size_um=(2., .7, .5), elapsed_times_s=[0., 1., 3.])
    destination = tmp_path / metric
    tracker = cellSegTrack(source, str(destination), tracking_args=settings, calibration=calibration)
    tracker.import_segmentation(labels, axes='TZYX')
    tracker.track()
    destination = Path(tracker.path_to_save)
    output = np.stack([np.load(destination / f'{t}.npy') for t in range(3)])
    np.testing.assert_array_equal(output > 0, labels > 0)
    # The first observed axial step is 2 um. Euclidean can
    # therefore exceed the unmatched-pair cost of 0.6
    # on an axial step of 2 um even after the motion prediction.
    observed = [int(np.max(frame)) for frame in output]
    assert observed == ([1, 2, 3] if metric == 'euclidean' else [1, 1, 1])
    saved = json.loads((destination / 'metadata.json').read_bytes())['args']['track_args']
    assert saved['motion_model'] == 'constant_velocity'
    assert saved['solver'] == solver
    assert saved['distance_metric'] == metric
    reopened = cellSegTrack(source, str(destination), tracking_args=saved)
    reopened.load()
    assert reopened._seg_args['model'] is None


CALIBRATED_DISTANCES = ((1., 1.), 4., 0., 1.)
MOTION_SETTINGS = dict(motion_model='constant_velocity', max_displacement=None,
                       max_lateral_displacement=4., max_axial_displacement=0., unmatched_cost=.6)


@pytest.mark.parametrize('bad_time', [
    True, False, np.bool_(True), 1+0j, np.complex64(1), np.nan, -np.inf,
    '1', np.array(1.), np.array([1.]), np.timedelta64(1, 's'), 10**400,
])
def test_direct_motion_rejects_nonreal_or_unrepresentable_times(bad_time):
    with pytest.raises(ValueError, match='elapsed acquisition times'):
        assignment_correspondence(observations([0., bad_time, 4.]), MOTION_SETTINGS, CALIBRATED_DISTANCES)


@pytest.mark.parametrize('times', [[1., 0., 4.], [0., 1., 1.], [0., 2., 1.],
                                   [-1.e308, 1.e308, 1.1e308]])
def test_direct_motion_rejects_reversed_rounded_or_overflowing_time_steps(times):
    with pytest.raises(ValueError, match='elapsed acquisition times'):
        assignment_correspondence(observations(times), MOTION_SETTINGS, CALIBRATED_DISTANCES)


@pytest.mark.parametrize('model', [None, False, 1, 'velocity', [], np.array(['last'])])
@pytest.mark.parametrize('entry_point', ['configuration', 'stream'])
def test_invalid_motion_models_are_rejected(model, entry_point):
    from qlivecell.celltrack.core.tracking.lap import lap_arguments, track_lap

    settings = dict(MOTION_SETTINGS, motion_model=model)
    with pytest.raises(ValueError, match='motion_model'):
        if entry_point == 'configuration':
            lap_arguments(settings)
        else:
            track_lap(iter(()), settings, CALIBRATED_DISTANCES)


@pytest.mark.parametrize('solver', ['dense', 'connected_components'])
@pytest.mark.parametrize('motion_model', [{}, {'motion_model': 'last'}])
def test_default_and_explicit_last_do_not_consume_times(solver, motion_model):
    settings = dict(MOTION_SETTINGS, solver=solver)
    del settings['motion_model']
    settings.update(motion_model)
    stream = observations([False, object(), np.array([0., 1.])])
    assert assignment_correspondence(stream, settings, CALIBRATED_DISTANCES) == [[], [[2, 1]], [[3, 2]]]


@pytest.mark.parametrize('solver', ['dense', 'connected_components'])
def test_distance_ranks_by_prediction_even_with_both_candidates_inside_gate(solver):
    stream = list(observations([0., 1., 3.]))[:2]
    stream.append(([4, 5], [[0., 3., 0.], [0., 5., 0.]], None, 3.))
    settings = dict(MOTION_SETTINGS, solver=solver)
    assert assignment_correspondence(stream, settings, CALIBRATED_DISTANCES)[-1] == [[4, 2], [5, 1]]
    settings['motion_model'] = 'last'
    assert assignment_correspondence(stream, settings, CALIBRATED_DISTANCES)[-1] == [[4, 1], [5, 2]]


@pytest.mark.parametrize('solver', ['dense', 'connected_components'])
def test_eligibility_uses_prediction_and_overlap_and_size_use_observed_sites(solver):
    from qlivecell.celltrack.core.tracking.lap import track_lap

    first = np.zeros((1, 4, 10), dtype=np.uint16)
    second = first.copy()
    third = first.copy()
    first[0, 1:3, 1:3] = 2
    second[0, 1:3, 3:5] = 3
    third[0, 1:3, 4:6] = 5
    third[0, 1, 6] = 6
    stream = [
        ([1], [[0., 1.5, 1.5]], first, 0.),
        ([2], [[0., 3.5, 1.5]], second, 1.),
        ([4, 5], [[0., 4.5, 1.5], [0., 6., 1.]], third, 2.),
    ]
    settings = dict(MOTION_SETTINGS, solver=solver, cost_weights={'overlap': 1., 'size': 1.})
    assert track_lap(stream, settings, CALIBRATED_DISTANCES, n_z_planes=1) == [
        [], [[2, 1]], [[4, 1], [5, 2]],
    ]


def test_elapsed_times_are_validated_on_empty_observations():
    stream = list(observations([0., 1., 4.]))
    stream[1] = ([], [], None, np.bool_(True))
    with pytest.raises(ValueError, match='elapsed acquisition times'):
        assignment_correspondence(stream, MOTION_SETTINGS, CALIBRATED_DISTANCES)


def test_empty_observation_does_not_transfer_velocity_to_new_identity():
    stream = list(observations([0., 1., 2., 3., 4.], centers=[0., 2., 4., 8., 9.]))
    stream[2] = ([], [], None, 2.)
    assert assignment_correspondence(stream, MOTION_SETTINGS, CALIBRATED_DISTANCES) == [
        [], [[2, 1]], [], [[4, 2]], [[5, 2]],
    ]


@pytest.mark.parametrize('timing', ['ome', 'manual_interval', 'absent'])
def test_public_timing_metadata_and_failure_before_relabel(tmp_path, timing):
    import tifffile

    from qlivecell import cellSegTrack

    labels = np.zeros((3, 9, 20), dtype=np.uint16)
    for observation_index, center_x in enumerate((3, 5, 11)):
        labels[observation_index, 2:5, center_x-1:center_x+2] = 21 + observation_index
    tiff_metadata = {'axes': 'TYX'}
    if timing == 'ome':
        tiff_metadata['Plane'] = {'DeltaT': [0., 1., 4.], 'DeltaTUnit': ['s'] * 3}
    calibration = {'time_interval_s': 2.} if timing == 'manual_interval' else {}
    source = tmp_path / 'movie.ome.tif'
    output = tmp_path / 'tracked'
    tifffile.imwrite(source, labels, ome=True, photometric='minisblack', metadata=tiff_metadata)
    settings = dict(MOTION_SETTINGS, method='lap', distance_units='px', z_th_units='planes')
    tracker = cellSegTrack(source, str(output), tracking_args=settings, calibration=calibration)
    tracker.import_segmentation(labels, axes='TYX')
    if timing == 'absent':
        original = [path.read_bytes() for path in sorted(output.glob('*.npy'))]
        with pytest.raises(ValueError, match='elapsed acquisition times'):
            tracker.track()
        assert [path.read_bytes() for path in sorted(output.glob('*.npy'))] == original
    else:
        tracker.track()
        output = Path(tracker.path_to_save)
        results = np.stack([np.load(output / f'{index}.npy') for index in range(len(labels))])
        np.testing.assert_array_equal(results[:, 0] > 0, labels > 0)
        assert [int(raster.max()) for raster in results] == [1, 1, 1]
