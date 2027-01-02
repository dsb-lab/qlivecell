import json

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.tracking import assignment, greedy, hungarian, lap, tracking
from qlivecell.celltrack.core.tracking.tracking import fill_tracking_args, tracking_distances


def settings(method):
    if method == 'greedy':
        shared = {'method': method}
        historical = dict(distance_th=4., z_th=1., distance_th_units='px', z_th_units='planes')
        canonical = dict(max_lateral_displacement=4., max_axial_displacement=1.)
    elif method == 'hungarian':
        shared = {'method': method}
        historical = dict(distance_units='px', z_th=1., z_th_units='planes',
                          cost_attributes=['distance', 'volume', 'shape'], cost_ratios=[-.25, .75, .125])
        canonical = dict(axial_penalty_threshold=1.,
                         cost_weights={'distance': -.25, 'representative_plane_area': .75, 'outline_distance': .125})
    else:
        shared = dict(max_lateral_displacement=4., max_axial_displacement=1., unmatched_cost=.6,
                      solver=method, cost_weights={'distance': 2., 'overlap': 1., 'size': 1.})
        historical = dict(method='assignment', distance_units='px', z_th_units='planes')
        canonical = dict(method='lap')
    canonical.update(lateral_distance_units='px', axial_distance_units='planes')
    return dict(shared, **historical), dict(shared, **canonical)


@pytest.mark.parametrize('method', ['greedy', 'hungarian', 'dense', 'connected_components'])
def test_json_round_trip_and_alias_equivalence(method):
    historical, canonical = settings(method)
    for threshold in ('max_lateral_displacement', 'max_axial_displacement', 'axial_penalty_threshold'):
        if threshold in canonical:
            canonical[threshold] = np.float32(canonical[threshold])
    resolved = fill_tracking_args(canonical)
    assert 'lateral_distance_units' in resolved and 'axial_distance_units' in resolved
    assert fill_tracking_args(json.loads(json.dumps(resolved))) == resolved
    resolve = lap.lap_distances if resolved['method'] == 'lap' else tracking_distances
    assert resolve((2., .4, .8), resolved, 3) == resolve((2., .4, .8), fill_tracking_args(historical), 3)


@pytest.mark.parametrize('method,canonical,alias,values', [
    ('greedy', 'max_lateral_displacement', 'distance_th', (3., 4.)),
    ('greedy', 'max_axial_displacement', 'z_th', (1., 2.)),
    ('greedy', 'lateral_distance_units', 'distance_th_units', ('um', 'px')),
    ('greedy', 'axial_distance_units', 'z_th_units', ('um', 'planes')),
    ('hungarian', 'axial_penalty_threshold', 'z_th', (1., 2.)),
    ('hungarian', 'lateral_distance_units', 'distance_units', ('um', 'px')),
    ('hungarian', 'axial_distance_units', 'z_th_units', ('um', 'planes')),
    ('dense', 'lateral_distance_units', 'distance_units', ('um', 'px')),
    ('connected_components', 'axial_distance_units', 'z_th_units', ('um', 'planes')),
])
def test_equal_aliases_and_conflicts(method, canonical, alias, values):
    _, options = settings(method)
    options.update({canonical: values[0], alias: values[0]})
    resolved = fill_tracking_args(options)
    assert resolved[canonical] == values[0]
    assert alias not in resolved
    options[alias] = values[1]
    with pytest.raises(ValueError, match=f'{canonical}.*{alias}'):
        fill_tracking_args(options)


@pytest.mark.parametrize('weights', [
    {'distance': 1.}, {'representative_plane_area': 1.}, {'outline_distance': 1.},
    {'distance': -.25, 'representative_plane_area': 0, 'outline_distance': 2.},
    {'volume': 1., 'representative_plane_area': 1., 'shape': .25}, {},
])
def test_hungarian_weight_forms_are_reusable(weights):
    resolved = fill_tracking_args(dict(method='hungarian', cost_weights=weights))
    assert set(resolved['cost_weights']) <= {'distance', 'representative_plane_area', 'outline_distance'}
    assert 'cost_ratios' not in resolved
    assert fill_tracking_args(json.loads(json.dumps(resolved))) == resolved


def test_hungarian_weight_conflicts_and_hard_gate_are_rejected():
    with pytest.raises(ValueError, match='representative_plane_area.*volume'):
        fill_tracking_args(dict(method='hungarian', cost_weights={'volume': 1., 'representative_plane_area': 2.}))
    with pytest.raises(ValueError, match='Conflicting Hungarian'):
        fill_tracking_args(dict(method='hungarian', cost_weights={'distance': 1.},
                                cost_attributes=['distance'], cost_ratios=[2.]))
    with pytest.raises(ValueError, match='Unknown hungarian.*max_axial_displacement'):
        fill_tracking_args(dict(method='hungarian', max_axial_displacement=2.))


def test_hungarian_equal_weight_forms_keep_legacy_numeric_inputs():
    ratios = [.5, -.25]
    args = fill_tracking_args(dict(method='hungarian', cost_attributes=['distance', 'shape'], cost_ratios=ratios,
                                   cost_weights={'distance': .5, 'outline_distance': -.25}))
    assert args['cost_ratios'] == ratios
    ratios[0] = 3.
    assert args['cost_ratios'] == [.5, -.25]
    assert 'cost_weights' not in args


def test_historical_and_canonical_function_keywords_and_thresholds():
    labels = [[2], [5]]
    centers = [[[0., 0., 0.]], [[0., 1., 0.]]]
    expected = tracking.greedy_tracking(TLabels=labels, TCenters=centers, lateral_scale=(1., 1.),
                                        dist_th=1., z_th=0., lab_max=2, z_scale=1.)
    assert expected == greedy.track_greedy(
        labels_by_observation=labels, centers_by_observation=centers, lateral_scale_yx=(1., 1.),
        max_lateral_displacement=1., max_axial_displacement=0., max_label=2, axial_scale=1.)
    assert expected[0] == [[2], [3]]

    historical = fill_tracking_args(dict(method='hungarian', cost_attributes=['distance'], cost_ratios=[1.]))
    expected = tracking.hungarian_tracking(TLabels=labels, TCenters=centers, TOutlines=None, TMasks=None,
                                           lateral_scale=(1., 1.), z_th=0., track_args=historical, lab_max=2, z_scale=1.)
    assert expected == hungarian.track_hungarian(
        labels_by_observation=labels, centers_by_observation=centers, outlines_by_observation=None,
        masks_by_observation=None, lateral_scale_yx=(1., 1.), axial_penalty_threshold=0.,
        tracking_args=historical, max_label=2, axial_scale=1.)
    assert assignment is lap
    historical = assignment.assignment_geometry(previous=centers[0], current=centers[1], scale=(1., 1.),
                                                 lateral_limit=1., axial_limit=0., z_scale=1., return_axial=True)
    canonical = lap.lap_geometry(previous_centers_zxy=centers[0], current_centers_zxy=centers[1],
                                 lateral_scale_yx=(1., 1.), lateral_limit=1., axial_limit=0., axial_scale=1.,
                                 return_axial=True)
    for expected_array, actual_array in zip(historical, canonical):
        np.testing.assert_array_equal(actual_array, expected_array)
    assert canonical[-1][0, 0]


@pytest.mark.parametrize('method', ['greedy', 'hungarian', 'dense', 'connected_components'])
def test_public_workflows_preserve_metadata_and_native_rasters(tmp_path, method):
    historical, canonical = settings(method)
    native = np.zeros((3, 2, 12, 14), dtype=np.uint16)
    for observation_index, (first_label, second_label) in enumerate([(10, 40), (40, 10), (200, 3)]):
        native[observation_index, 0, 2:5, 2+observation_index:5+observation_index] = first_label
        native[observation_index, 1, 7:10, 9:12] = second_label
    native[:, 0, 3, 3] = 0
    source = tmp_path / 'acquisition.ome.tif'
    tifffile.imwrite(source, np.where(native, 100, 2).astype(np.uint16), ome=True,
                     photometric='minisblack', metadata={'axes': 'TZYX'})
    source_bytes = source.read_bytes()

    saved_rasters = []
    cells_by_form = []
    for name, options in [('historical', historical), ('canonical', canonical), ('reused', fill_tracking_args(canonical))]:
        destination = tmp_path / name
        tracker = cellSegTrack(source, str(destination), tracking_args=options)
        tracker.import_segmentation(native, axes='TZYX')
        metadata = destination / 'metadata.json'
        metadata_bytes = metadata.read_bytes()
        tracker.track()
        saved_options = json.loads(metadata_bytes)['args']['track_args']
        assert fill_tracking_args(saved_options) == saved_options
        assert metadata.read_bytes() == metadata_bytes
        reopened = cellSegTrack(source, str(destination))
        reopened.load()
        assert reopened._seg_args['model'] is None
        assert metadata.read_bytes() == metadata_bytes
        cells_by_form.append([(int(cell.label), list(cell.times)) for cell in reopened.jitcells])
        saved_rasters.append([(destination / f'{t}.npy').read_bytes() for t in range(3)])
        for t in range(3):
            np.testing.assert_array_equal(np.load(destination / f'{t}.npy') > 0, native[t] > 0)
    assert saved_rasters[0] == saved_rasters[1] == saved_rasters[2]
    assert cells_by_form[0] == cells_by_form[1] == cells_by_form[2]
    assert source.read_bytes() == source_bytes
