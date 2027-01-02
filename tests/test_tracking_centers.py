from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.analysis import measure_instances
from qlivecell.celltrack import celltrack as workflow
from qlivecell.celltrack.core.tracking import tracking_tools
from qlivecell.celltrack.core.tracking.tracking import fill_tracking_args, _tracking_center_options


def asymmetric_cell():
    # The planes have 2, 3 and 5 voxels, at Z = 0, 2 and 6 respectively.
    coords = np.array([[0, 1, 2], [0, 3, 5], [2, 3, 3], [2, 4, 4], [2, 4, 7],
                       [6, 2, 8], [6, 3, 8], [6, 4, 8], [6, 4, 9], [6, 4, 10]])
    weights = np.array([45, 55, 5, 10, 15, 1, 1, 1, 1, 1])
    labels = np.zeros((7, 9, 13), np.uint16)
    image = np.zeros_like(labels)
    labels[tuple(coords.T)] = 17
    image[tuple(coords.T)] = weights
    return labels, image, coords, weights


@pytest.mark.parametrize('method', ['weighted', 'geometric'])
@pytest.mark.parametrize('policy,plane', [('maximum_fluorescence', 0), ('geometric_center', 2), ('maximum_area', 6)])
def test_representative_center_and_independent_plane_selection(method, policy, plane):
    labels, image, coords, weights = asymmetric_cell()
    ids, _, _, centers = tracking_tools._tracking_observation_features(
        labels, image, None, (method, 'representative_plane', policy),
    )
    select = coords[:, 0] == plane
    expected = np.average(coords[select], axis=0, weights=weights[select] if method == 'weighted' else None)
    assert ids == [16]
    np.testing.assert_allclose(centers[0], expected[[0, 2, 1]], rtol=0, atol=1e-14)
    if policy == 'geometric_center':
        assert plane == measure_instances(labels, properties=['central_plane'])[17]['central_plane']


@pytest.mark.parametrize('method', ['weighted', 'geometric'])
def test_volumetric_centers_are_fractional(method):
    labels, image, coords, weights = asymmetric_cell()
    _, _, _, centers = tracking_tools._tracking_observation_features(labels, image, None, (method, 'volume', None))
    expected = np.average(coords, axis=0, weights=weights if method == 'weighted' else None)
    assert expected[0] % 1 != 0
    np.testing.assert_allclose(centers[0], expected[[0, 2, 1]], rtol=0, atol=1e-14)


@pytest.mark.parametrize('scope', ['representative_plane', 'volume'])
@pytest.mark.parametrize('method', ['weighted', 'geometric'])
def test_single_plane_reduces_to_two_dimensional_center(scope, method):
    labels, image, coords, weights = asymmetric_cell()
    _, _, _, centers = tracking_tools._tracking_observation_features(labels[:1], image[:1], None,
                                                                       (method, scope, 'geometric_center' if scope == 'representative_plane' else None))
    expected = np.average(coords[:2], axis=0, weights=weights[:2] if method == 'weighted' else None)
    np.testing.assert_allclose(centers[0], expected[[0, 2, 1]], rtol=0, atol=1e-14)


@pytest.mark.parametrize('policy', ['maximum_fluorescence', 'maximum_area', 'geometric_center'])
def test_plane_ties_choose_lowest_occupied_index(policy):
    labels = np.zeros((7, 5, 8), np.uint16)
    labels[1, 1:3, 2:4] = 4
    labels[5, 2:4, 3:5] = 4
    _, _, _, centers = tracking_tools._tracking_observation_features(labels, labels, None,
                                                                    ('weighted', 'representative_plane', policy))
    assert centers == [[1., 2.5, 1.5]]


@pytest.mark.parametrize('scope,policy', [('volume', None), ('representative_plane', 'maximum_area')])
def test_dark_cells_use_the_geometric_center(scope, policy):
    labels, _, _, _ = asymmetric_cell()
    zeros = np.zeros_like(labels)
    weighted = tracking_tools._tracking_observation_features(labels, zeros, None, ('weighted', scope, policy))
    geometric = tracking_tools._tracking_observation_features(labels, None, None, ('geometric', scope, policy))
    assert weighted == geometric


@pytest.mark.parametrize('value', [-1., np.nan, np.inf, -np.inf])
def test_opt_in_weights_reject_invalid_foreground(value):
    labels, image, coords, _ = asymmetric_cell()
    image = image.astype(float)
    image[tuple(coords[0])] = value
    with pytest.raises(ValueError, match='finite nonnegative intensities.*17'):
        tracking_tools._tracking_observation_features(labels, image, None, ('weighted', 'volume', None))
    # Geometry-only computation ignores fluorescence, including invalid foreground weights.
    assert tracking_tools._tracking_observation_features(labels, None, None, ('geometric', 'volume', None))[0] == [16]


def test_fluorescence_plane_selection_allows_finite_signed_totals_only():
    labels, image, coords, _ = asymmetric_cell()
    image = -image.astype(float)
    _, _, _, centers = tracking_tools._tracking_observation_features(labels, image, None,
                                                                    ('geometric', 'representative_plane', 'maximum_fluorescence'))
    assert centers[0][0] == 6
    image[tuple(coords[0])] = np.nan
    with pytest.raises(ValueError, match='finite section totals.*17'):
        tracking_tools._tracking_observation_features(labels, image, None,
                                                       ('geometric', 'representative_plane', 'maximum_fluorescence'))


@pytest.mark.parametrize('args,match', [
    ({'center_method': 'intensity'}, 'center_method'), ({'center_method': True}, 'center_method'),
    ({'center_scope': 'image'}, 'center_scope'), ({'center_scope': 3}, 'center_scope'),
    ({'plane_selection': 'central_plane'}, 'plane_selection'),
    ({'plane_selection': 'first'}, 'plane_selection'), ({'plane_selection': None}, 'plane_selection'),
    ({'center_scope': 'volume', 'plane_selection': 'maximum_area'}, 'plane_selection'),
    ({'center_scope': 'volume', 'plane_selection': None}, 'plane_selection'),
    ({'method': 'hungarian', 'cost_attributes': ['shape'], 'cost_ratios': [1], 'center_scope': 'volume'}, 'active Hungarian'),
    ({'method': 'hungarian', 'cost_attributes': ['distance'], 'cost_ratios': [0], 'center_method': 'geometric'}, 'active Hungarian'),
])
def test_tracking_center_configuration_rejects_incompatible_values(args, match):
    with pytest.raises(ValueError, match=match):
        fill_tracking_args({'method': 'greedy', **args})


def test_default_arguments_do_not_add_metadata_keys():
    args = fill_tracking_args({'method': 'greedy'})
    assert _tracking_center_options(args) == ('weighted', 'representative_plane', 'maximum_fluorescence')
    assert {'center_method', 'center_scope', 'plane_selection'}.isdisjoint(args)


@pytest.mark.parametrize('seed', range(8))
def test_independent_legacy_hungarian_masks_and_outlines_are_exact(seed):
    rng = np.random.default_rng(seed)
    labels = rng.choice(np.array([0, 0, 0, 19, 3, 6, 12], np.uint16), size=(4, 12, 14))
    labels[0][labels[0] == 3] = 0  # Labels that appear later must retain first-plane ordering.
    image = rng.integers(-20, 32, labels.shape, dtype=np.int16)
    plane_labels, outlines, masks = tracking_tools.prepare_labels_stack_for_tracking(labels[None])
    expected_ids, expected_outlines, expected_masks, expected_centers = tracking_tools.get_labels_centers(
        image[None], plane_labels, outlines, masks,
    )
    ids, outlines, masks, centers = tracking_tools._tracking_observation_features(
        labels, None, image, ('geometric', 'volume', None), use_volume=True, use_shape=True,
    )
    assert ids == expected_ids[0]
    for mask, expected in zip(masks, expected_masks[0], strict=True):
        np.testing.assert_array_equal(mask, expected, strict=True)
    for outline, expected in zip(outlines, expected_outlines[0], strict=True):
        np.testing.assert_array_equal(outline, expected, strict=True)
    assert centers != expected_centers[0]


def save_acquisition(tmp_path, images):
    source = tmp_path / 'acquisition.ome.tif'
    tifffile.imwrite(source, images, ome=True, photometric='minisblack', metadata={'axes': 'TZYX'})
    return source


def track_opts(method, **changes):
    args = dict(method=method, center_scope='volume', center_method='geometric', z_th_units='planes', z_th=1)
    if method == 'greedy':
        args.update(distance_th_units='px', distance_th=4.)
    else:
        args.update(distance_units='px', cost_attributes=['distance'], cost_ratios=[1.])
    args.update(changes)
    return args


@pytest.mark.parametrize('method', ['greedy', 'hungarian'])
@pytest.mark.parametrize('slices', [1, 3])
def test_pure_geometry_track_skips_image_reads_and_preserves_saved_data(tmp_path, method, slices):
    labels = np.zeros((4, slices, 13, 19), np.uint16)
    for t, ids in enumerate([(7, 3), (3, 7), (0, 0), (7, 3)]):
        labels[t, :, 3:6, 2:5] = ids[0]
        labels[t, 0, 8:11, 12:15] = ids[1]
    source = save_acquisition(tmp_path, np.where(labels, 100, 2).astype(np.uint16))
    original = source.read_bytes()
    destination = tmp_path / 'results'
    tracker = cellSegTrack(source, str(destination), tracking_args=track_opts(method))
    tracker.import_segmentation(labels, axes='TZYX')
    metadata = (destination / 'metadata.json').read_bytes()
    read = workflow.read_split_times

    def read_label(*args, **kwargs):
        assert kwargs.get('extension') == '.npy'
        return read(*args, **kwargs)

    with (patch.object(workflow, 'read_split_times', side_effect=read_label),
          patch.object(workflow, 'prepare_labels_stack_for_tracking', side_effect=AssertionError('legacy outlines')),
          patch.object(tracking_tools, 'quickhull_2d', side_effect=AssertionError('unused outlines'))):
        tracker.track()
    tracked_destination = Path(tracker.path_to_save)
    tracked = np.stack([np.load(tracked_destination / f'{t}.npy') for t in range(4)])
    assert tracked[0, 0, 3, 2] == tracked[1, 0, 3, 2] != tracked[3, 0, 3, 2]
    assert tracked[0, 0, 8, 12] == tracked[1, 0, 8, 12] != tracked[3, 0, 8, 12]
    np.testing.assert_array_equal(tracked != 0, labels != 0)
    assert (destination / 'metadata.json').read_bytes() == metadata
    reopened = cellSegTrack(source, str(tracked_destination))
    reopened.load()
    assert reopened._seg_args['model'] is None
    assert source.read_bytes() == original


@pytest.mark.parametrize('units,limit,linked', [('planes', 0, False), ('planes', 1, True),
                                                ('um', .49, False), ('um', .5, True), ('um', .51, True)])
def test_fractional_axial_centers_are_compared_without_rounding(tmp_path, units, limit, linked):
    labels = np.zeros((2, 3, 8, 11), np.uint16)
    labels[0, 0, 3, 4] = 5
    labels[0, 1, 3, 3:6] = 5
    labels[1, :2, 3, 3:6] = 8
    source = save_acquisition(tmp_path, np.where(labels, 20, 2).astype(np.uint16))
    destination = tmp_path / 'results'
    args = track_opts('greedy', z_th=limit, z_th_units=units, distance_th_units='um' if units == 'um' else 'px')
    tracker = cellSegTrack(source, str(destination), calibration={'voxel_size_um': [2., .7, .4]}, tracking_args=args)
    tracker.import_segmentation(labels, axes='TZYX')
    tracker.track()
    destination = Path(tracker.path_to_save)
    physical_link = np.load(destination / '0.npy')[0, 3, 4] == np.load(destination / '1.npy')[0, 3, 4]
    assert bool(physical_link) is linked


@pytest.mark.parametrize('selection', [
    dict(center_method='geometric'),
    dict(center_method='weighted', plane_selection='maximum_fluorescence'),
])
def test_native_center_intensity_and_legacy_cost_conversion_are_independent(tmp_path, selection):
    labels = np.zeros((2, 2, 8, 11), np.uint16)
    labels[:, 0, 2:4, 2:4] = 7
    labels[:, 1, 2:5, 2:5] = 7
    image = np.where(labels > 0, 20, 0).astype(np.uint16)
    image[:, 1] *= 3  # Native intensity favors the second plane, both totals convert to zero at uint8.
    source = save_acquisition(tmp_path, image)
    args = track_opts('hungarian', center_scope='representative_plane',
                      cost_attributes=['distance', 'volume', 'shape'], cost_ratios=[.6, .2, .2], **selection)
    tracker = cellSegTrack(source, str(tmp_path / 'results'), tracking_args=args, batch_args={'dtype': 'uint8'})
    _, outlines, masks, centers = tracker._get_tracking_features(labels, range(2))
    assert [frame[0][0] for frame in centers] == [1, 1]
    assert [len(frame[0]) for frame in masks] == [4, 4]
    assert all(outline[0][:, 0].max() == 3 for outline in outlines)


@pytest.mark.parametrize('options', [{}, dict(center_method='weighted', center_scope='representative_plane',
                                               plane_selection='maximum_fluorescence')])
def test_legacy_signed_zero_sum_behavior_is_reserved_for_implicit_centers(tmp_path, options):
    labels = np.zeros((2, 2, 8, 11), np.uint16)
    labels[:, 0, 2, 2:4] = 7
    labels[:, 1, 2, 4:6] = 7
    image = np.zeros_like(labels, dtype=np.int16)
    image[:, 0, 2, 2:4] = [8, -8]
    image[:, 1, 2, 4:6] = [0, 0]
    source = save_acquisition(tmp_path, image)
    tracker = cellSegTrack(source, str(tmp_path / 'results'), tracking_args=dict(method='greedy', **options))
    if options:
        with pytest.raises(ValueError, match='finite nonnegative intensities'):
            tracker._get_tracking_features(labels, range(2))
    else:
        _, _, _, centers = tracker._get_tracking_features(labels, range(2))
        assert centers == [[[0, 2.5, 2.]], [[0, 2.5, 2.]]]


@pytest.mark.parametrize('segmentation_method', ['custom2D', 'custom3D'])
def test_volume_centers_after_segmentation_and_cross_z_association(tmp_path, segmentation_method):
    labels = np.zeros((2, 3, 12, 16), np.uint16)
    labels[0, :, 3:6, 4:7] = labels[1, :, 3:6, 5:8] = 4
    labels[0, :2, 8:10, 11:14] = labels[1, :2, 8:10, 11:14] = 9
    source = save_acquisition(tmp_path, labels)
    outputs = []
    for scope in ('representative_plane', 'volume'):
        def predict(image):
            if segmentation_method == 'custom3D':
                return image[:, 0]
            return image[0]

        destination = tmp_path / scope
        tracker = cellSegTrack(
            source, str(destination), tracking_args=track_opts('greedy', center_scope=scope),
            concatenation3D_args=dict(distance_th_units='px', correction_method=None, centroid_method='geometric'),
            segmentation_args=dict(method=segmentation_method, model=predict, compute_center_method='weighted_centroid'),
        )
        tracker.run()
        assert tracker._seg_args['compute_center_method'] == 'weighted_centroid'
        outputs.append(np.stack([np.load(destination / f'{t}.npy') for t in range(2)]))
    np.testing.assert_array_equal(outputs[0], outputs[1])
    np.testing.assert_array_equal(outputs[1] > 0, labels > 0)


def test_geometry_centers_do_not_supply_missing_physical_calibration(tmp_path):
    labels = np.zeros((2, 2, 10, 12), np.uint16)
    labels[:, :, 2:5, 2:5] = 3
    source = save_acquisition(tmp_path, labels)
    destination = tmp_path / 'results'
    tracker = cellSegTrack(source, str(destination), tracking_args=track_opts('greedy', distance_th_units='um'))
    tracker.import_segmentation(labels, axes='TZYX')
    before = [(destination / f'{t}.npy').read_bytes() for t in range(2)]
    with pytest.raises(ValueError, match='requires X and Y pixel sizes'):
        tracker.track()
    assert before == [(destination / f'{t}.npy').read_bytes() for t in range(2)]


def test_size_cost_alone_needs_no_outline_in_opt_in_feature_preparation():
    labels, image, _, _ = asymmetric_cell()
    before = labels.copy(), image.copy()
    with patch.object(tracking_tools, 'quickhull_2d', side_effect=AssertionError('unused outline')):
        _, outlines, masks, _ = tracking_tools._tracking_observation_features(
            labels, None, image, ('geometric', 'volume', None), use_volume=True,
        )
    assert outlines == [None]
    np.testing.assert_array_equal(masks[0], np.array([[2, 1], [5, 3]]))
    np.testing.assert_array_equal(labels, before[0])
    np.testing.assert_array_equal(image, before[1])


@pytest.mark.parametrize('selection,weighting', [
    (dict(center_scope='representative_plane'), 'weighted'),
    (dict(center_method='geometric'), 'geometric'),
    (dict(center_scope='representative_plane', center_method='geometric'), 'geometric'),
])
def test_omitted_selection_defaults_to_area_for_explicit_representative_centers(selection, weighting):
    args = fill_tracking_args(dict(method='greedy', **selection))
    assert _tracking_center_options(args) == (weighting, 'representative_plane', 'maximum_area')
    assert 'plane_selection' not in args


@pytest.mark.parametrize('selection,linked', [
    pytest.param({}, False, id='historical-brightest-plane'),
    pytest.param(dict(center_scope='representative_plane', center_method='geometric'), True,
                 id='explicit-scope-and-weighting-default-to-area'),
    pytest.param(dict(center_scope='representative_plane'), True, id='explicit-scope-defaults-to-area'),
    pytest.param(dict(center_scope='representative_plane', center_method='geometric',
                      plane_selection='maximum_fluorescence'), False, id='explicit-fluorescence-override'),
])
def test_historical_and_explicit_defaults_track_different_sections(tmp_path, selection, linked):
    labels = np.zeros((2, 3, 10, 12), np.uint16)
    labels[:, 0, 3:6, 4] = 7
    labels[:, 2, 3:6, 3:6] = 7
    images = np.where(labels != 0, 10, 0).astype(np.uint16)
    images[0, 0] *= 10
    images[1, 2] *= 10
    source = save_acquisition(tmp_path, images)
    destination = tmp_path / 'results'
    args = dict(method='greedy', distance_th_units='px', z_th_units='planes', z_th=0, **selection)
    tracker = cellSegTrack(source, str(destination), tracking_args=args)
    tracker.import_segmentation(labels, axes='TZYX')
    tracker.track()
    destination = Path(tracker.path_to_save)
    tracked = [np.load(destination / f'{t}.npy') for t in range(2)]
    np.testing.assert_array_equal(np.asarray(tracked) > 0, labels > 0)
    assert bool(tracked[0][0, 3, 4] == tracked[1][0, 3, 4]) is linked
