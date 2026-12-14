import sys
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.segmentation.preprocessing import check_preprocessing_args
from qlivecell.celltrack.core.segmentation.segmentation import cell_segmentation3D, fill_segmentation_args


class OmniposeModel:
    dim = 2
    nchan = 2

    def eval(self, image, *, normalize=True, invert=False, rescale=None, diameter=None,
             flow_threshold=.4, mask_threshold=0., min_size=15, max_size=None, tile=False,
             tile_overlap=.1, bsize=224, batch_size=8, niter=None, omni=False,
             augment=False, interp=True, cluster=False, suppress=None, affinity_seg=False,
             boundary_seg=False, despur=False, diam_threshold=12., verbose=False,
             channels=None, channel_axis=None, z_axis=None, do_3D=False, stitch_threshold=0.,
             resample=True, net_avg=True, compute_masks=True, hdbscan=False, flow_factor=5.,
             hysteresis=True, cellprob_threshold=None, dist_threshold=None, **kwargs):
        raise AssertionError('Use a prepared model result for each test.')


def test_omnipose_grayscale_preserves_cyx_and_protects_native_signal():
    model = OmniposeModel()
    image = np.arange(60, dtype=np.float32).reshape(1, 2, 5, 6)
    original = image.copy()
    args, kwargs = fill_segmentation_args(dict(method='omnipose2D', model=model, input_channels=[1], normalize=False))

    def eval(plane, **options):
        np.testing.assert_array_equal(plane, original[0, 1:2])
        assert options['channels'] is None and options['channel_axis'] == 0
        assert options['omni'] and not options['net_avg']
        assert not options['normalize']
        assert options['resample'] and options['compute_masks']
        assert not options['do_3D'] and options['stitch_threshold'] == 0
        plane.fill(0)
        raster = np.zeros(plane.shape[-2:], dtype=np.int64)
        raster[1:4, 1:4] = 8
        raster[2, 2] = 0
        raster[4, 5] = 8
        return raster, None, None

    with patch.object(model, 'eval', side_effect=eval):
        _, masks, _ = cell_segmentation3D(image, args, kwargs, channel_selection=[1], analysis_channel=0)
    np.testing.assert_array_equal(image, original)
    assert len(masks[0]) == 1 and len(masks[0][0]) == 9
    assert [2, 2] not in masks[0][0].tolist()
    assert [5, 4] in masks[0][0].tolist()


def test_omnipose_two_channel_order_and_native_restoration():
    model = OmniposeModel()
    image = np.arange(36, dtype=np.float32).reshape(1, 3, 3, 4)
    args, kwargs = fill_segmentation_args(dict(method='omnipose2D', model=model, input_channels=[2, 0]))
    preparation = check_preprocessing_args([dict(method='spatial_resampling', scope='plane', scale=2)],
                                           spatial_shape=(1, 3, 4))

    def eval(plane, **options):
        assert options['channels'] is None and options['channel_axis'] == 0
        assert plane.shape == (2, 6, 8)
        np.testing.assert_array_equal(plane[0] - plane[1], 24.)
        raster = np.zeros((6, 8), dtype=np.uint32)
        raster[2:4, 4:6] = 900
        return raster, None, None

    with patch.object(model, 'eval', side_effect=eval):
        _, masks, _ = cell_segmentation3D(image, args, kwargs, channel_selection=[2, 0], preprocessing_args=preparation)
    np.testing.assert_array_equal(masks[0][0], [[2, 1]])


@pytest.mark.parametrize('raster, message', [(np.zeros((4, 5), float), 'integer YX'),
    (np.zeros((5, 4), int), 'matching YX'), (np.full((4, 5), -1), 'non-negative'), (np.ones((4, 5), bool), 'integer YX')])
def test_omnipose_rejects_malformed_rasters(raster, message):
    model = OmniposeModel()
    args, kwargs = fill_segmentation_args(dict(method='omnipose2D', model=model))
    with patch.object(model, 'eval', return_value=(raster, None, None)), pytest.raises(ValueError, match=message):
        cell_segmentation3D(np.ones((1, 1, 4, 5)), args, kwargs)


def test_omnipose_reopens_without_backend(tmp_path):
    source = tmp_path / 'source.ome.tif'
    tifffile.imwrite(source, np.full((2, 8, 9), 20, dtype=np.uint16), ome=True,
                     photometric='minisblack', metadata={'axes': 'TYX'})
    model = OmniposeModel()
    result = np.zeros((8, 9), dtype=np.int32)
    result[2:6, 2:6] = 7
    result[3, 3] = 0
    path = tmp_path / 'results'
    tracker = cellSegTrack(source, str(path), segmentation_args=dict(method='omnipose2D', model=model))
    with patch.object(model, 'eval', side_effect=[(result, None, None), (np.zeros_like(result), None, None)]):
        tracker.cell_segmentation()
    with patch.dict(sys.modules, {'cellpose_omni': None, 'omnipose': None}):
        reopened = cellSegTrack(source, str(path))
        reopened.load()
    assert reopened._seg_args['model'] is None
    assert not np.load(path / '1.npy').any()
    cell, = reopened.jitcells
    np.testing.assert_array_equal(cell.masks[0][0], np.argwhere(result > 0)[:, ::-1])


@pytest.mark.parametrize('nchan, channels', [(1, [4]), (3, [4, 2, 0]), (5, [3, 0, 4, 1, 2])])
def test_omnipose_preserves_all_selected_channels(nchan, channels):
    model = OmniposeModel()
    model.nchan = nchan
    image = np.arange(60, dtype=np.uint16).reshape(1, 5, 3, 4)
    args, kwargs = fill_segmentation_args(dict(method='omnipose2D', model=model))

    def eval(plane, **options):
        assert options['channels'] is None and options['channel_axis'] == 0
        assert plane.dtype == np.float32
        np.testing.assert_array_equal(plane, image[0, channels])
        return np.zeros((3, 4), dtype=np.int32), None, None

    with patch.object(model, 'eval', side_effect=eval):
        _, masks, _ = cell_segmentation3D(image, args, kwargs, channel_selection=channels)
    assert masks == [[]]


def test_omnipose_checks_channel_count_after_preprocessing():
    model = OmniposeModel()
    model.nchan = 5
    image = np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4)
    preparation = check_preprocessing_args([dict(method='channel_combination', scope='plane', weights=[1., 2.])],
                                           spatial_shape=(1, 3, 4))
    args, kwargs = fill_segmentation_args(dict(method='omnipose2D', model=model))

    def eval(plane, **options):
        assert options['channels'] is None and options['channel_axis'] == 0
        np.testing.assert_array_equal(plane[0], image[0, 0] + 2 * image[0, 1])
        assert plane.shape == (1, 3, 4)
        return np.zeros((3, 4), dtype=np.int32), None, None

    with patch.object(model, 'eval', side_effect=eval):
        cell_segmentation3D(image, args, kwargs, preprocessing_args=preparation)


@pytest.mark.parametrize('nchan, shape, message', [
    (2, (1, 3, 3, 4), 'one prepared input channel or all'),
    (3, (1, 2, 3, 4), 'one prepared input channel or all'),
    (2, (1, 2, 1, 4), 'at least two pixels along Y and X'),
    (2, (1, 2, 4, 1), 'at least two pixels along Y and X'),
])
def test_omnipose_rejects_incompatible_prepared_images(nchan, shape, message):
    model = OmniposeModel()
    model.nchan = nchan
    args, kwargs = fill_segmentation_args(dict(method='omnipose2D', model=model))
    with pytest.raises(ValueError, match=message):
        cell_segmentation3D(np.ones(shape), args, kwargs)


@pytest.mark.parametrize('nchan', [0, -1, True, 2.0])
def test_omnipose_rejects_invalid_model_channel_counts(nchan):
    model = OmniposeModel()
    model.nchan = nchan
    with pytest.raises(TypeError, match='positive input channel count'):
        fill_segmentation_args(dict(method='omnipose2D', model=model))


def test_omnipose_accepts_empty_boolean_raster():
    model = OmniposeModel()
    args, kwargs = fill_segmentation_args(dict(method='omnipose2D', model=model))
    result = np.zeros((4, 5), dtype=bool)
    with patch.object(model, 'eval', return_value=(result, None, None)):
        _, masks, _ = cell_segmentation3D(np.ones((1, 1, 4, 5)), args, kwargs)
    assert masks == [[]]


def test_omnipose_forwards_reconstruction_options():
    model = OmniposeModel()
    args, kwargs = fill_segmentation_args(dict(
        method='omnipose2D', model=model, augment=True, interp=False, cluster=True,
        suppress=False, affinity_seg=True, despur=True, diam_threshold=20., mask_threshold=-1.,
    ))
    result = np.zeros((4, 5), dtype=np.uint32)
    with patch.object(model, 'eval', return_value=(result, None, None)) as evaluate:
        cell_segmentation3D(np.ones((1, 1, 4, 5)), args, kwargs)
    options = evaluate.call_args.kwargs
    assert options['omni'] and options['augment'] and options['cluster']
    assert options['affinity_seg'] and options['despur'] and not options['boundary_seg']
    assert not options['interp'] and not options['suppress']
    assert options['diam_threshold'] == 20. and options['mask_threshold'] == -1.
    assert 'cellprob_threshold' not in options and 'dist_threshold' not in options


def test_omnipose_allows_upstream_legacy_reconstruction():
    model = OmniposeModel()
    args, kwargs = fill_segmentation_args(dict(method='omnipose2D', model=model, omni=False))
    result = np.zeros((4, 5), dtype=np.uint32)
    with patch.object(model, 'eval', return_value=(result, None, None)) as evaluate:
        cell_segmentation3D(np.ones((1, 1, 4, 5)), args, kwargs)
    assert evaluate.call_args.kwargs['omni'] is False
    assert evaluate.call_args.kwargs['resample'] is True


def test_omnipose_rejects_combined_boundary_and_affinity_modes():
    model = OmniposeModel()
    with pytest.raises(ValueError, match='boundary_seg and affinity_seg cannot be combined'):
        fill_segmentation_args(dict(method='omnipose2D', model=model, boundary_seg=True, affinity_seg=True))


@pytest.mark.parametrize('name', [
    'channels', 'channel_axis', 'z_axis', 'do_3D', 'stitch_threshold', 'resample',
    'net_avg', 'compute_masks', 'hdbscan', 'flow_factor', 'hysteresis',
    'cellprob_threshold', 'dist_threshold',
])
def test_omnipose_excludes_controlled_and_unsupported_options(name):
    model = OmniposeModel()
    with pytest.raises(Exception, match=f'key {name} is not a correct argument'):
        fill_segmentation_args(dict(method='omnipose2D', model=model, **{name: None}))


@pytest.mark.parametrize('checkpoints', ['model.pt', ['model.pt'], ['first.pt', 'second.pt']])
def test_omnipose_accepts_checkpoint_path_and_lists(checkpoints):
    model = OmniposeModel()
    model.pretrained_model = checkpoints
    args, _ = fill_segmentation_args(dict(method='omnipose2D', model=model))
    assert args['model'] is model
    assert model.pretrained_model is checkpoints


def test_omnipose_rejects_multiple_checkpoint_tuple():
    model = OmniposeModel()
    model.pretrained_model = ('first.pt', 'second.pt')
    with pytest.raises(TypeError, match='requires a list for multiple checkpoint paths'):
        fill_segmentation_args(dict(method='omnipose2D', model=model))


def test_omnipose_accepts_model_without_checkpoint_attribute():
    model = OmniposeModel()
    assert not hasattr(model, 'pretrained_model')
    args, _ = fill_segmentation_args(dict(method='omnipose2D', model=model))
    assert args['model'] is model
    assert not hasattr(model, 'pretrained_model')
