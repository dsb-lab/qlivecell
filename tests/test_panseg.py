import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.segmentation.preprocessing import check_preprocessing_args
from qlivecell.celltrack.core.segmentation.segmentation import cell_segmentation3D, check_segmentation_args, fill_segmentation_args


def upstream(predict, watershed, multicut):
    return patch.dict(sys.modules, {
        'panseg.functionals.prediction.prediction': SimpleNamespace(unet_prediction=predict),
        'panseg.functionals.segmentation.segmentation': SimpleNamespace(dt_watershed=watershed, multicut=multicut),
    })


def test_panseg_preserves_multicut_zero_region_and_uses_achieved_spacing():
    shape = (3, 5, 6)
    stack = np.stack((np.zeros(shape), np.ones(shape)), axis=1).astype(np.float32)
    prep = check_preprocessing_args([dict(method='spatial_resampling', scope='volume', scale=2)],
                                    spatial_shape=shape, segment3D=True, voxel_size=(2., .8, .6))
    args, kwargs = fill_segmentation_args(dict(method='panseg3D', model='zoo', patch=(4, 8, 8),
                                               distance_units='um', threshold=.4, beta=.6))
    working = np.ones((6, 10, 12), dtype=np.int32) * 7
    working[..., :6] = 0
    field = np.zeros(working.shape, dtype=np.float32)

    def predict(image, **options):
        assert options['model_name'] == 'zoo' and options['patch'] == (4, 8, 8)
        assert options['input_layout'] == 'ZYX' and options['device'] == 'cpu'
        np.testing.assert_array_equal(image, np.ones(working.shape))
        image.fill(2)
        return field[None]

    def watershed(boundary, **options):
        assert boundary is field or np.shares_memory(boundary, field)
        assert options['pixel_pitch'] == (1., .4, .3) and options['threshold'] == .4
        return working + 1

    def multicut(boundary, superpixels, **options):
        np.testing.assert_array_equal(superpixels, working + 1)
        assert options['beta'] == .6
        return working

    original = stack.copy()
    with upstream(predict, watershed, multicut):
        _, masks, labels = cell_segmentation3D(stack, args, kwargs, channel_selection=[1],
                                               preprocessing_args=prep, voxel_size=(2., .8, .6))
    np.testing.assert_array_equal(stack, original)
    assert labels == [[0, 7]] * 3
    assert [len(mask) for mask in masks[0]] == [15, 15]


@pytest.mark.parametrize('state', ['empty', 'partial', 'over-capacity', 'nonfinite'])
def test_panseg_checks_graph_partition(state):
    shape = (2, 4, 5)
    field = np.zeros(shape, np.float32)
    superpixels = np.ones(shape, np.int32)
    result = np.ones(shape, np.int32)
    if state == 'empty':
        superpixels.fill(0)
    elif state == 'partial':
        superpixels[0] = 0
    elif state == 'over-capacity':
        superpixels[0] = 2
        result[0] = 0
        result[1] = 65535
    else:
        field[0] = np.nan
    args, kwargs = fill_segmentation_args(dict(method='panseg3D', model='zoo', patch=shape))
    predict = Mock(return_value=field)
    dt = Mock(return_value=superpixels)
    graph = Mock(return_value=result)
    with upstream(predict, dt, graph):
        if state == 'empty':
            assert cell_segmentation3D(np.ones((2, 1, 4, 5)), args, kwargs)[1] == [[], []]
        else:
            with pytest.raises((ValueError, OverflowError)):
                cell_segmentation3D(np.ones((2, 1, 4, 5)), args, kwargs)
    assert graph.call_count == int(state == 'over-capacity')
    if dt.called:
        assert dt.call_args.kwargs['pixel_pitch'] is None


def test_panseg_reopens_without_dependency(tmp_path):
    source = tmp_path / 'source.ome.tif'
    tifffile.imwrite(source, np.ones((2, 3, 7, 9), dtype=np.uint16), ome=True,
                     photometric='minisblack', metadata={'axes': 'TZYX'})
    result = np.ones((3, 7, 9), dtype=np.uint32)
    result[..., 4:] = 7
    path = tmp_path / 'results'
    tracker = cellSegTrack(source, str(path), segmentation_args=dict(method='panseg3D', model='zoo', patch=(3, 7, 9)))
    with upstream(Mock(return_value=np.zeros(result.shape)), Mock(return_value=result), Mock(return_value=result)):
        tracker.cell_segmentation()
    with patch.dict(sys.modules, {'panseg': None}):
        reopened = cellSegTrack(source, str(path))
        reopened.load()
    assert reopened._seg_args['model'] is None
    assert len(reopened.jitcells) == 2
    assert all(list(cell.zs[0]) == [0, 1, 2] for cell in reopened.jitcells)
    np.testing.assert_array_equal(np.load(path / '0.npy'), np.where(result == 7, 2, 1))


def test_panseg_uses_upstream_defaults():
    configuration = dict(method='panseg3D', model='zoo')
    check_segmentation_args(configuration)
    args, kwargs = fill_segmentation_args(configuration)
    shape = (2, 4, 5)
    predict = Mock(return_value=np.zeros(shape, np.float32))
    watershed = Mock(return_value=np.zeros(shape, np.int32))
    graph = Mock()
    with upstream(predict, watershed, graph):
        _, masks, labels = cell_segmentation3D(np.ones((2, 1, 4, 5)), args, kwargs)
    assert masks == labels == [[], []]
    assert predict.call_args.kwargs['patch'] is None
    assert predict.call_args.kwargs['patch_halo'] is None
    assert watershed.call_args.kwargs['alpha'] == 1.
    assert watershed.call_args.kwargs['apply_nonmax_suppression'] is False
    graph.assert_not_called()


def test_panseg_forwards_watershed_options_and_runs_multicut():
    shape = (2, 4, 5)
    args, kwargs = fill_segmentation_args(dict(method='panseg3D', model='zoo', patch=None,
                                               alpha=.6, apply_nonmax_suppression=True, post_minsize=9))
    superpixels = np.ones(shape, np.uint32)
    superpixels[..., 2:] = 2
    predict = Mock(return_value=np.zeros(shape, np.float32))
    watershed = Mock(return_value=superpixels)
    graph = Mock(return_value=superpixels)
    with upstream(predict, watershed, graph):
        _, masks, labels = cell_segmentation3D(np.ones((2, 1, 4, 5)), args, kwargs)
    assert labels == [[0, 1], [0, 1]]
    assert [len(mask) for mask in masks[0]] == [8, 12]
    assert predict.call_args.kwargs['patch'] is None
    assert watershed.call_args.kwargs['alpha'] == .6
    assert watershed.call_args.kwargs['apply_nonmax_suppression'] is True
    assert graph.call_args.args[1] is superpixels
    assert graph.call_args.kwargs['post_minsize'] == 9


@pytest.mark.parametrize('post_minsize', [0, 39, 40])
def test_panseg_retains_single_compartment_without_graph(post_minsize):
    shape = (2, 4, 5)
    superpixels = np.full(shape, 7, np.uint64)
    args, kwargs = fill_segmentation_args(dict(method='panseg3D', model='zoo', post_minsize=post_minsize))
    graph = Mock()
    with upstream(Mock(return_value=np.zeros(shape, np.float32)), Mock(return_value=superpixels), graph):
        _, masks, labels = cell_segmentation3D(np.ones((2, 1, 4, 5)), args, kwargs)
    assert labels == [[6], [6]]
    assert [len(plane[0]) for plane in masks] == [20, 20]
    graph.assert_not_called()


def test_panseg_cleans_small_single_compartment_with_elf():
    shape = (2, 4, 5)
    field = np.zeros(shape, np.float32)
    superpixels = np.full(shape, 7, np.uint64)
    reflooded = np.ones(shape, np.uint32)
    reflooded[..., 2:] = 2
    cleanup = Mock(return_value=(reflooded, 2))
    graph = Mock()
    args, kwargs = fill_segmentation_args(dict(method='panseg3D', model='zoo', post_minsize=41))
    with upstream(Mock(return_value=field), Mock(return_value=superpixels), graph):
        with patch.dict(sys.modules, {'elf.segmentation.watershed': SimpleNamespace(apply_size_filter=cleanup)}):
            _, masks, labels = cell_segmentation3D(np.ones((2, 1, 4, 5)), args, kwargs)
    seeds, scores, cutoff = cleanup.call_args.args
    np.testing.assert_array_equal(seeds, np.ones(shape, np.uint32))
    assert seeds.dtype == np.uint32
    assert scores is field and cutoff == 41
    assert labels == [[0, 1], [0, 1]]
    assert [len(mask) for mask in masks[0]] == [8, 12]
    graph.assert_not_called()


@pytest.mark.parametrize('raster', [np.zeros((2, 4, 4), np.int32), np.zeros((2, 4, 5), np.float32),
                                    np.full((2, 4, 5), -1, np.int32)])
def test_panseg_rejects_invalid_watershed_raster(raster):
    shape = (2, 4, 5)
    args, kwargs = fill_segmentation_args(dict(method='panseg3D', model='zoo'))
    graph = Mock()
    with upstream(Mock(return_value=np.zeros(shape, np.float32)), Mock(return_value=raster), graph):
        with pytest.raises(ValueError, match='watershed must return a matching nonnegative integer ZYX raster'):
            cell_segmentation3D(np.ones((2, 1, 4, 5)), args, kwargs)
    graph.assert_not_called()


def test_panseg_propagates_multicut_failure():
    shape = (2, 4, 5)
    superpixels = np.ones(shape, np.uint32)
    superpixels[1] = 2
    args, kwargs = fill_segmentation_args(dict(method='panseg3D', model='zoo'))
    graph = Mock(side_effect=RuntimeError('upstream multicut failure'))
    with upstream(Mock(return_value=np.zeros(shape, np.float32)), Mock(return_value=superpixels), graph):
        with pytest.raises(RuntimeError, match='upstream multicut failure'):
            cell_segmentation3D(np.ones((2, 1, 4, 5)), args, kwargs)
